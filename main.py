import asyncio
import base64
import json
import os
import re
import secrets

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from groq import AsyncGroq

app = FastAPI()

# ---------------------------------------------------------------- config
GROQ_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
GEMINI_LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")
# Shared secret. Set ROBOT_TOKEN in Render env vars; leave empty to disable auth.
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
groq_client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

# Audio from Gemini Live: 24 kHz, 16-bit mono PCM = 48000 bytes/sec
BYTES_PER_SEC = 24000 * 2
AUDIO_CHUNK = 2048  # must be an even number of bytes

# ---------------------------------------------------------------- state
robot_ws: WebSocket | None = None
web_clients: set[WebSocket] = set()
latest_frame: bytes | None = None
capture_lock = asyncio.Lock()
background_tasks: set[asyncio.Task] = set()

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

    <button id="captureBtn" onclick="captureFrame()" disabled>Capture Frame &amp; Speak</button>
    <div class="result" id="result">AI vision description will appear here and play on the robot speaker.</div>
  </div>

  <script>
    const token = new URLSearchParams(location.search).get('token') || '';
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const ws = new WebSocket(proto + location.host + '/ws/web?token=' + encodeURIComponent(token));
    ws.binaryType = 'arraybuffer';

    const statusEl = document.getElementById('status');
    const imgEl = document.getElementById('stream');
    const placeholderEl = document.getElementById('placeholder');
    const captureBtn = document.getElementById('captureBtn');
    const resultEl = document.getElementById('result');

    let lastUrl = null;
    let robotOnline = false;
    let hasFrame = false;
    let busy = false;
    let connected = false;

    function updateButton() {
      captureBtn.disabled = !(connected && robotOnline && hasFrame && !busy);
    }

    ws.onopen = () => { connected = true; statusEl.textContent = 'Connected to Cloud Relay'; updateButton(); };
    ws.onclose = () => { connected = false; statusEl.textContent = 'Disconnected from server'; updateButton(); };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (lastUrl) URL.revokeObjectURL(lastUrl);
        const blob = new Blob([event.data], { type: 'image/jpeg' });
        lastUrl = URL.createObjectURL(blob);
        imgEl.src = lastUrl;
        imgEl.style.display = 'block';
        placeholderEl.style.display = 'none';
        hasFrame = true;
        updateButton();
        return;
      }
      const data = JSON.parse(event.data);
      if (data.type === 'robot_status') {
        robotOnline = data.online;
        if (!robotOnline) {
          hasFrame = false;
          imgEl.style.display = 'none';
          placeholderEl.style.display = 'block';
        }
        statusEl.textContent = robotOnline ? 'Robot Online \\u2014 Live Stream Active' : 'Waiting for ESP32-S3...';
        updateButton();
      } else if (data.type === 'vision_text') {
        resultEl.textContent = data.text;
      } else if (data.type === 'capture_done') {
        busy = false;
        updateButton();
      }
    };

    function captureFrame() {
      if (ws.readyState === WebSocket.OPEN && !busy) {
        busy = true;
        updateButton();
        resultEl.textContent = 'Analyzing frame and generating voice...';
        ws.send(JSON.stringify({ type: 'capture_frame' }));
      }
    }
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------- helpers
def token_ok(ws: WebSocket) -> bool:
    if not ROBOT_TOKEN:
        return True
    given = ws.query_params.get("token", "")
    return secrets.compare_digest(given, ROBOT_TOKEN)


async def broadcast_json(payload: dict):
    msg = json.dumps(payload)
    for client in list(web_clients):
        try:
            await client.send_text(msg)
        except Exception:
            web_clients.discard(client)


async def describe_image(jpeg_bytes: bytes) -> str:
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    resp = await groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe what you see in front of the camera in 1-2 short, natural spoken sentences. Reply with the description only."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        max_completion_tokens=400,  # headroom in case the model emits reasoning first
    )
    text = resp.choices[0].message.content or ""
    # Strip any <think>...</think> block from reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text or "I could not describe the image."


async def speak(text: str):
    """Generate speech with Gemini Live and stream it, paced, to the robot."""
    ws = robot_ws
    if ws is None:
        return

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
            )
        ),
        system_instruction=types.Content(
            parts=[types.Part(text="You are a voice. Read the user's text aloud naturally, exactly as written, and add nothing.")]
        ),
    )
    prompt = f"Read this aloud: {text}"

    try:
        async with gemini_client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=config) as session:
            try:
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=prompt)]),
                    turn_complete=True,
                )
            except Exception:
                # Some native-audio models only accept text as realtime input
                await session.send_realtime_input(text=prompt)

            pending = bytearray()
            async for response in session.receive():
                sc = response.server_content
                if sc and sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            pending.extend(part.inline_data.data)
                            while len(pending) >= AUDIO_CHUNK:
                                chunk = bytes(pending[:AUDIO_CHUNK])
                                del pending[:AUDIO_CHUNK]
                                if robot_ws is not ws:  # robot reconnected/disconnected
                                    return
                                await ws.send_bytes(chunk)
                                # pace slightly faster than real time so the ESP buffer never starves
                                await asyncio.sleep(AUDIO_CHUNK / BYTES_PER_SEC * 0.9)
                if sc and sc.turn_complete:
                    break

            tail = len(pending) - (len(pending) % 2)
            if tail and robot_ws is ws:
                await ws.send_bytes(bytes(pending[:tail]))
    except Exception as e:
        print(f"Audio streaming error: {e}")


async def handle_capture():
    if capture_lock.locked():
        return
    async with capture_lock:
        frame = latest_frame
        try:
            if not frame:
                await broadcast_json({"type": "vision_text", "text": "No camera frame available yet."})
                return
            try:
                text = await describe_image(frame)
            except Exception as e:
                print(f"Vision error: {e}")
                await broadcast_json({"type": "vision_text", "text": f"Vision error: {e}"})
                return
            # Show the text immediately, then speak
            await broadcast_json({"type": "vision_text", "text": text})
            await speak(text)
        finally:
            await broadcast_json({"type": "capture_done"})


def spawn(coro):
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)


# ---------------------------------------------------------------- routes
@app.get("/")
async def index():
    return HTMLResponse(HTML_PAGE)


@app.websocket("/ws/web")
async def web_endpoint(ws: WebSocket):
    if not token_ok(ws):
        await ws.close(code=1008)
        return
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
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "capture_frame":
                spawn(handle_capture())  # don't block this socket's receive loop
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Web socket error: {e}")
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
    if not token_ok(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    robot_ws = ws
    await broadcast_json({"type": "robot_status", "online": True})
    if len(web_clients) > 0:
        try:
            await ws.send_text(json.dumps({"type": "stream", "enabled": True}))
        except Exception:
            pass

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                latest_frame = data
                for client in list(web_clients):
                    try:
                        await client.send_bytes(data)
                    except Exception:
                        web_clients.discard(client)
    except Exception as e:
        print(f"Robot socket error: {e}")
    finally:
        # Only clean up if we're still the active robot connection.
        # (A fast reconnect may already have replaced us.)
        if robot_ws is ws:
            robot_ws = None
            latest_frame = None
            await broadcast_json({"type": "robot_status", "online": False})