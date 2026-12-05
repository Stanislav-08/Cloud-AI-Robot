import os
import json
import base64
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from groq import Groq

app = FastAPI()

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

robot_ws: WebSocket | None = None
web_clients: set[WebSocket] = set()
latest_frame: bytes | None = None

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Robot Vision Preview</title>
  <style>
    body { background: #06141B; color: #E2E8F0; font-family: system-ui, sans-serif; display: flex; justify-content: center; padding: 24px; margin: 0; }
    .card { background: #11212D; border-radius: 20px; padding: 24px; width: 100%; max-width: 460px; text-align: center; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }
    .status { font-size: 13px; color: #00D1C1; margin-bottom: 14px; font-weight: 600; }
    .viewport { width: 100%; aspect-ratio: 4 / 3; background: #06141B; border-radius: 14px; overflow: hidden; display: flex; align-items: center; justify-content: center; border: 2px solid #253745; }
    img { width: 100%; height: 100%; object-fit: cover; display: none; }
    .placeholder { color: #64748B; font-size: 14px; }
    button { margin-top: 18px; width: 100%; padding: 14px; background: #00D1C1; color: #06141B; border: none; border-radius: 14px; font-size: 16px; font-weight: 700; cursor: pointer; }
    button:disabled { background: #253745; color: #64748B; cursor: not-allowed; }
    .result { margin-top: 16px; padding: 14px; background: #06141B; border-radius: 12px; font-size: 14px; line-height: 1.5; color: #CBD5E1; min-height: 44px; text-align: left; }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin: 0 0 6px 0;">ESP32-S3 Camera View</h2>
    <div class="status" id="status">Connecting to server...</div>

    <div class="viewport">
      <span class="placeholder" id="placeholder">Waiting for camera stream...</span>
      <img id="stream" alt="Live Camera Stream" />
    </div>

    <button id="captureBtn" onclick="captureFrame()" disabled>Capture Frame & Speak</button>
    <div class="result" id="result">AI vision description will appear here and play on the robot speaker.</div>
  </div>

  <script>
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const ws = new WebSocket(proto + location.host + '/ws/web');
    ws.binaryType = 'arraybuffer';

    const statusEl = document.getElementById('status');
    const imgEl = document.getElementById('stream');
    const placeholderEl = document.getElementById('placeholder');
    const captureBtn = document.getElementById('captureBtn');
    const resultEl = document.getElementById('result');
    let lastUrl = null;

    ws.onopen = () => statusEl.textContent = 'Connected to Cloud Relay';
    ws.onclose = () => {
      statusEl.textContent = 'Disconnected from server';
      captureBtn.disabled = true;
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (lastUrl) URL.revokeObjectURL(lastUrl);
        const blob = new Blob([event.data], { type: 'image/jpeg' });
        lastUrl = URL.createObjectURL(blob);
        imgEl.src = lastUrl;
        imgEl.style.display = 'block';
        placeholderEl.style.display = 'none';
        captureBtn.disabled = false;
      } else {
        const data = JSON.parse(event.data);
        if (data.type === 'robot_status') {
          statusEl.textContent = data.online ? 'Robot Online — Live Stream Active' : 'Waiting for ESP32-S3...';
          captureBtn.disabled = !data.online;
        } else if (data.type === 'vision_text') {
          resultEl.textContent = data.text;
          captureBtn.disabled = false;
        }
      }
    };

    function captureFrame() {
      if (ws.readyState === WebSocket.OPEN) {
        captureBtn.disabled = true;
        resultEl.textContent = 'Analyzing frame and generating voice...';
        ws.send(JSON.stringify({ type: 'capture_frame' }));
      }
    }
  </script>
</body>
</html>
"""

async def describe_and_speak(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    resp = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe what you see in front of the camera in 1-2 short, natural spoken sentences."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            ]
        }],
        max_tokens=100
    )
    description = resp.choices[0].message.content.strip()

    if robot_ws:
        config = types.LiveConnectConfig(
            response_modalities=[types.LiveModality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
                )
            )
        )
        try:
            async with gemini_client.aio.live.connect(model="gemini-3.8-live", config=config) as session:
                await session.send(input=f"Read this aloud naturally without adding anything else: {description}", end_of_turn=True)
                async for response in session.receive():
                    server_content = response.server_content
                    if server_content and server_content.model_turn:
                        for part in server_content.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                await robot_ws.send_bytes(part.inline_data.data)
                    if server_content and server_content.turn_complete:
                        break
        except Exception as e:
            print(f"Audio streaming error: {e}")

    return description

async def broadcast_json(payload: dict):
    msg = json.dumps(payload)
    for client in list(web_clients):
        try:
            await client.send_text(msg)
        except Exception:
            web_clients.discard(client)

@app.get("/")
async def index():
    return HTMLResponse(HTML_PAGE)

@app.websocket("/ws/web")
async def web_endpoint(ws: WebSocket):
    await ws.accept()
    web_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "robot_status", "online": robot_ws is not None}))
    except Exception:
        web_clients.discard(ws)
        return

    if robot_ws and len(web_clients) == 1:
        try:
            await robot_ws.send_text(json.dumps({"type": "stream", "enabled": True}))
        except Exception:
            pass

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            if data.get("type") == "capture_frame" and latest_frame:
                text = await describe_and_speak(latest_frame)
                await broadcast_json({"type": "vision_text", "text": text})
    except WebSocketDisconnect:
        pass
    finally:
        web_clients.discard(ws)
        if robot_ws and len(web_clients) == 0:
            try:
                await robot_ws.send_text(json.dumps({"type": "stream", "enabled": False}))
            except Exception:
                pass

@app.websocket("/ws/robot")
async def robot_endpoint(ws: WebSocket):
    global robot_ws, latest_frame
    await ws.accept()
    robot_ws = ws
    await broadcast_json({"type": "robot_status", "online": True})
    if len(web_clients) > 0:
        try:
            await robot_ws.send_text(json.dumps({"type": "stream", "enabled": True}))
        except Exception:
            pass

    try:
        while True:
            try:
                msg = await ws.receive()
            except WebSocketDisconnect:
                break
            except Exception:
                break

            if "bytes" in msg:
                latest_frame = msg["bytes"]
                for client in list(web_clients):
                    try:
                        await client.send_bytes(latest_frame)
                    except Exception:
                        web_clients.discard(client)
    finally:
        robot_ws = None
        await broadcast_json({"type": "robot_status", "online": False})