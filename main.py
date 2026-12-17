import asyncio
import base64
import json
import os
import re
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from groq import AsyncGroq

# ---------------------------------------------------------------- config
GROQ_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
# Live model. gemini-2.5-flash-native-audio-preview-12-2025 was shut down on Nov 17, 2026
# (Google's recommended replacement is gemini-3.8-live). Override with the env var if
# you want to try a newer one, e.g. gemini-4-live.
GEMINI_LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")
VOICE_NAME = os.environ.get("GEMINI_VOICE", "Enceladus")   # same voice as the old Jarvis robot
LIVE_SEARCH = os.environ.get("LIVE_SEARCH", "1") == "1"    # let Gemini use Google Search
# Wake word ("Hey Jarvis"). Applies to the robot's own microphone, so it only answers when
# addressed. The browser microphone never needs it (you start that conversation yourself).
WAKE_REQUIRED = os.environ.get("WAKE_REQUIRED", "0") == "0"
# Keep a Gemini session open whenever the robot is online, so it can answer without any browser.
AUTO_CONVERSATION = os.environ.get("AUTO_CONVERSATION", "1") == "1"
FOLLOWUP_SECONDS = 8.0   # after an answer, follow-ups work without the wake word
# Shared secret. Set ROBOT_TOKEN in Render env vars; leave empty to disable auth.
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")
# Half duplex = ignore the microphone while the robot is speaking.
# Prevents the phone mic from hearing the robot speaker and answering itself.
HALF_DUPLEX = os.environ.get("HALF_DUPLEX", "1") == "1"

SYSTEM_PROMPT = (
    "You are Jarvis, a witty, helpful miniature AI assistant living inside a small desk robot "
    "with a camera. You are bilingual: you understand and speak both English and Bulgarian (български). "
    "ALWAYS reply in the language the user just spoke: Bulgarian if they speak Bulgarian, English if they speak English. "
    "If the user asks you to switch language, do so and keep it until they ask again. "
    "Speak calmly and slightly formal, like a polished butler. In English call the user sir; "
    "in Bulgarian address them politely as господине. "
    "The user speaks with an accent, so if a word is unclear guess the most likely word from the context; "
    "only if you truly cannot tell, politely ask them to repeat. "
    "Your name is Jarvis; in Bulgarian it is written Джарвис and it may sound like Charvis, Yarvis, Harvis or Travis. "
    "Answer in at most two short sentences. Never read out URLs or sources. "
    "If a message starts with [READ ALOUD], read the text after it aloud naturally, "
    "exactly as written, and add nothing."
)

gemini_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
    http_options={"api_version": "v1beta"},
)
groq_client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

# Gemini output audio: 24 kHz, 16-bit mono PCM = 48000 bytes/sec
BYTES_PER_SEC = 24000 * 2
AUDIO_CHUNK = 2048       # bytes, must be even
LEAD_SECONDS = 3.0       # the robot buffers ~4 s itself, so we may run this far ahead of real time
PREBUFFER_SECONDS = 0.0  # the robot does its own jitter buffering now
PREBUFFER_MAX_WAIT = 1.0
CHUNK_SECONDS = AUDIO_CHUNK / BYTES_PER_SEC

# ---------------------------------------------------------------- state
robot_ws: WebSocket | None = None
web_clients: set[WebSocket] = set()
latest_frame: bytes | None = None

capture_lock = asyncio.Lock()
background_tasks: set[asyncio.Task] = set()

audio_queue: asyncio.Queue = asyncio.Queue()   # (generation, pcm_chunk) -> robot speaker
audio_gen = 0                                   # bumped on flush/interrupt to drop stale audio
play_clock = 0.0                                # loop time when robot finishes playing what we sent

conv_task: asyncio.Task | None = None
awake_until = 0.0                               # follow-ups allowed without wake word until this time
force_play = False                              # next reply must be played (used for [READ ALOUD])
last_mic_source = "web"                       # who sent the latest microphone audio: "web" or "robot"
last_conv_start = 0.0
reply_complete = True                           # Gemini finished the current reply
live_in: asyncio.Queue | None = None            # ("audio"|"text", payload) -> Gemini session

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Robot Vision &amp; Voice</title>
  <style>
    body { background: #06141B; color: #E2E8F0; font-family: system-ui, sans-serif; display: flex; justify-content: center; padding: 24px; margin: 0; }
    .card { background: #11212D; border-radius: 20px; padding: 24px; width: 100%; max-width: 460px; text-align: center; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }
    .status { font-size: 13px; color: #00D1C1; margin-bottom: 14px; font-weight: 600; }
    .viewport { width: 100%; aspect-ratio: 4 / 3; background: #06141B; border-radius: 14px; overflow: hidden; display: flex; align-items: center; justify-content: center; border: 2px solid #253745; }
    img { width: 100%; height: 100%; object-fit: cover; display: none; }
    .placeholder { color: #64748B; font-size: 14px; }
    button { margin-top: 14px; width: 100%; padding: 14px; background: #00D1C1; color: #06141B; border: none; border-radius: 14px; font-size: 16px; font-weight: 700; cursor: pointer; }
    button.secondary { background: #253745; color: #E2E8F0; }
    button.live { background: #F43F5E; color: #fff; }
    button:disabled { background: #253745; color: #64748B; cursor: not-allowed; }
    .result { margin-top: 16px; padding: 14px; background: #06141B; border-radius: 12px; font-size: 14px; line-height: 1.5; color: #CBD5E1; min-height: 44px; text-align: left; }
    .log { margin-top: 14px; max-height: 220px; overflow-y: auto; text-align: left; }
    .bubble { padding: 8px 12px; border-radius: 12px; margin: 6px 0; font-size: 14px; line-height: 1.4; max-width: 88%; }
    .bubble.user { background: #253745; margin-left: auto; }
    .bubble.model { background: #06141B; border: 1px solid #253745; }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin: 0 0 6px 0;">ESP32-S3 Robot</h2>
    <div class="status" id="status">Connecting to server...</div>

    <div class="viewport">
      <span class="placeholder" id="placeholder">Waiting for camera stream...</span>
      <img id="stream" alt="Live Camera Stream" />
    </div>

    <button id="convBtn" onclick="toggleConversation()" disabled>Start conversation</button>
    <button id="captureBtn" class="secondary" onclick="captureFrame()" disabled>Look &amp; describe</button>

    <div class="log" id="log"></div>
    <div class="result" id="result">Start a conversation to talk with the robot (your phone or PC mic is used, the robot speaker answers).</div>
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
    const convBtn = document.getElementById('convBtn');
    const resultEl = document.getElementById('result');
    const logEl = document.getElementById('log');

    let lastUrl = null;
    let robotOnline = false;
    let hasFrame = false;
    let busy = false;
    let connected = false;
    let convActive = false;
    let wantConv = false;
    let serverAuto = false;
    let micStream = null, audioCtx = null, micNode = null;

    // ---- UI state
    function updateButtons() {
      captureBtn.disabled = !(connected && robotOnline && hasFrame && !busy);
      convBtn.disabled = !connected;
      if (serverAuto) {
        convBtn.className = micStream ? 'live' : '';
        convBtn.textContent = micStream ? 'Stop talking from this device' : 'Talk from this device';
      } else {
        convBtn.className = (convActive || wantConv) ? 'live' : '';
        convBtn.textContent = convActive ? 'Stop conversation' : (wantConv ? 'Starting...' : 'Start conversation');
      }
    }

    // ---- transcript bubbles
    let lastRole = null, lastEl = null, turnOpen = false;
    function addTranscript(role, text) {
      if (!lastEl || lastRole !== role || !turnOpen) {
        lastEl = document.createElement('div');
        lastEl.className = 'bubble ' + role;
        logEl.appendChild(lastEl);
        lastRole = role;
        turnOpen = true;
      }
      lastEl.textContent += text;
      logEl.scrollTop = logEl.scrollHeight;
    }

    // ---- microphone -> 16 kHz PCM16 chunks (100 ms)
    const workletCode = `
      class Pcm16k extends AudioWorkletProcessor {
        constructor() { super(); this.ratio = sampleRate / 16000; this.acc = 0; this.sum = 0; this.n = 0; this.buf = []; }
        process(inputs) {
          const ch = inputs[0] && inputs[0][0];
          if (!ch) return true;
          for (let i = 0; i < ch.length; i++) {
            this.sum += ch[i]; this.n++; this.acc += 1;
            if (this.acc >= this.ratio) {
              this.acc -= this.ratio;
              this.buf.push(this.sum / this.n);
              this.sum = 0; this.n = 0;
            }
          }
          if (this.buf.length >= 1600) {
            const out = new Int16Array(this.buf.length);
            for (let i = 0; i < this.buf.length; i++) {
              const s = Math.max(-1, Math.min(1, this.buf[i]));
              out[i] = s * 32767;
            }
            this.port.postMessage(out.buffer, [out.buffer]);
            this.buf = [];
          }
          return true;
        }
      }
      registerProcessor('pcm16k', Pcm16k);
    `;

    async function startMic() {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const url = URL.createObjectURL(new Blob([workletCode], { type: 'application/javascript' }));
      await audioCtx.audioWorklet.addModule(url);
      const src = audioCtx.createMediaStreamSource(micStream);
      micNode = new AudioWorkletNode(audioCtx, 'pcm16k');
      micNode.port.onmessage = (e) => {
        if (convActive && ws.readyState === WebSocket.OPEN) ws.send(e.data);
      };
      const mute = audioCtx.createGain();
      mute.gain.value = 0;
      src.connect(micNode);
      micNode.connect(mute);
      mute.connect(audioCtx.destination);
    }

    function stopMic() {
      try { if (micNode) micNode.disconnect(); } catch (e) {}
      try { if (audioCtx) audioCtx.close(); } catch (e) {}
      if (micStream) micStream.getTracks().forEach(t => t.stop());
      micNode = null; audioCtx = null; micStream = null;
    }

    async function toggleConversation() {
      if (serverAuto) {   // the robot keeps its own session; this button only switches THIS device's mic
        if (micStream) { stopMic(); }
        else {
          try { await startMic(); } catch (e) { resultEl.textContent = 'Microphone unavailable: ' + e.message; }
        }
        updateButtons();
        return;
      }
      if (convActive || wantConv) {
        wantConv = false;
        stopMic();
        ws.send(JSON.stringify({ type: 'conversation', action: 'stop' }));
        updateButtons();
        return;
      }
      try {
        await startMic();
      } catch (e) {
        resultEl.textContent = 'Microphone unavailable: ' + e.message;
        return;
      }
      wantConv = true;
      updateButtons();
      ws.send(JSON.stringify({ type: 'conversation', action: 'start' }));
    }

    // ---- websocket
    ws.onopen = () => { connected = true; statusEl.textContent = 'Connected to Cloud Relay'; updateButtons(); };
    ws.onclose = () => { connected = false; convActive = false; wantConv = false; stopMic(); statusEl.textContent = 'Disconnected from server'; updateButtons(); };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (lastUrl) URL.revokeObjectURL(lastUrl);
        const blob = new Blob([event.data], { type: 'image/jpeg' });
        lastUrl = URL.createObjectURL(blob);
        imgEl.src = lastUrl;
        imgEl.style.display = 'block';
        placeholderEl.style.display = 'none';
        hasFrame = true;
        updateButtons();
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
        updateButtons();
      } else if (data.type === 'vision_text') {
        resultEl.textContent = data.text;
      } else if (data.type === 'notice') {
        resultEl.textContent = data.text;
      } else if (data.type === 'capture_done') {
        busy = false;
        updateButtons();
      } else if (data.type === 'conversation_state') {
        convActive = data.active;
        serverAuto = !!data.auto;
        if (data.active) {
          wantConv = false;
          resultEl.textContent = serverAuto
            ? 'The robot is listening on its own microphone (say "Hey Jarvis"). You can also talk from this device.'
            : 'Listening... just talk. The robot answers on its speaker.';
        } else if (!serverAuto) {
          wantConv = false;
          stopMic();
        }
        updateButtons();
      } else if (data.type === 'transcript') {
        addTranscript(data.role, data.text);
      } else if (data.type === 'turn_end') {
        turnOpen = false;
      }
    };

    function captureFrame() {
      if (ws.readyState === WebSocket.OPEN && !busy) {
        busy = true;
        updateButtons();
        resultEl.textContent = 'Analyzing frame...';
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


def spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    return task


# ---------------------------------------------------------------- wake word ("Hey Jarvis")
# Ported from the old Jarvis robot: tolerant of accents, Cyrillic and mis-hearings.
_CYR = ["a", "b", "v", "g", "d", "e", "j", "z", "i", "y", "k", "l", "m", "n", "o", "p",
        "r", "s", "t", "u", "f", "h", "ts", "ch", "sh", "sht", "a", "i", "", "e", "yu", "ya"]


def sound_skeleton(text: str) -> str:
    out = []
    for ch in text.lower():
        if "a" <= ch <= "z":
            out.append(ch)
        elif "\u0430" <= ch <= "\u044f":
            out.append(_CYR[ord(ch) - 0x430])
        elif ch in "\u0456\u0457":
            out.append("i")
        elif ch == "\u0454":
            out.append("e")
        else:
            out.append(" ")
    return "".join(out).replace("dzh", "j").replace("dj", "j").replace("zh", "j")


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sounds_like_jarvis(w: str) -> bool:
    n = len(w)
    if n < 4 or n > 9:
        return False
    if w in ("travis", "gervais", "jarbis", "arvis"):
        return True
    d = levenshtein(w, "jarvis")
    return d <= 1 or (d <= 2 and n >= 6)


def heard_wake_word(text: str) -> bool:
    """True if something that sounds like 'Jarvis' is near the start or the very end."""
    tokens = sound_skeleton(text.replace("<noise>", " ")).split()[:20]
    n = len(tokens)
    for k, t in enumerate(tokens):
        if not (k < 4 or k >= n - 2):
            continue
        if sounds_like_jarvis(t):
            return True
        if k + 1 < n and sounds_like_jarvis(t + tokens[k + 1]):  # "jar vis"
            return True
    return False


def decide_play(heard: str) -> bool:
    """Should the reply to this turn be played on the robot speaker?"""
    global force_play
    if force_play:
        force_play = False
        return True
    if last_mic_source != "robot" or not WAKE_REQUIRED:
        return True
    if time.monotonic() < awake_until:
        return True
    return heard_wake_word(heard)


# ---------------------------------------------------------------- audio out (paced to the robot speaker)
def enqueue_audio(chunk: bytes):
    global reply_complete
    reply_complete = False
    audio_queue.put_nowait((audio_gen, chunk))


async def audio_player():
    """Send PCM chunks to the robot at real-time speed, with a small jitter buffer."""
    global play_clock
    loop = asyncio.get_running_loop()
    while True:
        gen, chunk = await audio_queue.get()
        if gen != audio_gen:
            continue
        now = loop.time()
        if play_clock <= now:
            # Starting a reply (or recovering from an underrun): let a little audio pile up
            # first, so network hiccups don't turn into gaps in the speech.
            deadline = now + PREBUFFER_MAX_WAIT
            while ((audio_queue.qsize() + 1) * CHUNK_SECONDS < PREBUFFER_SECONDS
                   and not reply_complete and gen == audio_gen and loop.time() < deadline):
                await asyncio.sleep(0.02)
            if gen != audio_gen:
                continue
            now = loop.time()
            play_clock = now
        wait = play_clock - now - LEAD_SECONDS
        if wait > 0:
            await asyncio.sleep(wait)
            if gen != audio_gen:
                continue
        ws = robot_ws
        if ws is None:
            continue
        try:
            await ws.send_bytes(chunk)
        except Exception:
            continue
        play_clock += len(chunk) / BYTES_PER_SEC


async def flush_audio():
    """Drop everything queued and tell the robot to silence its buffer (used on interrupt/stop)."""
    global audio_gen, play_clock
    audio_gen += 1
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
    play_clock = asyncio.get_running_loop().time()
    ws = robot_ws
    if ws is not None:
        try:
            await ws.send_text(json.dumps({"type": "flush"}))
        except Exception:
            pass


# ---------------------------------------------------------------- Gemini Live
def build_live_config(search: bool = True) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        system_instruction=types.Content(parts=[types.Part(text=SYSTEM_PROMPT)]),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        tools=[types.Tool(google_search=types.GoogleSearch())] if (search and LIVE_SEARCH) else None,
    )


async def send_text(session, text: str):
    try:
        await session.send_realtime_input(text=text)
    except Exception:
        await session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=text)]),
            turn_complete=True,
        )


async def pump_responses(session, one_shot: bool):
    """Read Gemini's replies; push audio to the paced queue, transcripts to the web page.
    In conversation mode a reply is only played if Jarvis was addressed (see decide_play)."""
    global awake_until, reply_complete
    carry = bytearray()
    turn_in = ""
    pending_out = ""
    decided = one_shot
    play = True
    a_bytes, a_first, a_last, a_maxgap = 0, 0.0, 0.0, 0.0   # delivery stats for the log
    while True:
        got_message = False
        async for response in session.receive():
            got_message = True
            sc = response.server_content
            if not sc:
                continue

            if sc.interrupted:  # user barged in
                carry.clear()
                decided = one_shot
                await flush_audio()

            if not one_shot and sc.input_transcription and sc.input_transcription.text:
                turn_in += sc.input_transcription.text
                await broadcast_json({"type": "transcript", "role": "user", "text": sc.input_transcription.text})

            if sc.model_turn:
                for part in sc.model_turn.parts or []:
                    data = part.inline_data.data if part.inline_data else None
                    if not data:
                        continue
                    now_t = time.monotonic()
                    if a_bytes == 0:
                        a_first = now_t
                    elif now_t - a_last > a_maxgap:
                        a_maxgap = now_t - a_last
                    a_last = now_t
                    a_bytes += len(data)
                    if not decided:  # first audio of a reply: was Jarvis addressed?
                        decided = True
                        play = decide_play(turn_in)
                        print(f"You: {turn_in!r} -> {'reply' if play else 'ignored (no wake word)'}")
                        if play and pending_out:
                            await broadcast_json({"type": "transcript", "role": "model", "text": pending_out})
                            pending_out = ""
                        if not play:
                            await broadcast_json({"type": "notice", "text": f'Ignored (say "Hey Jarvis" first). Heard: {turn_in}'})
                    if not play:
                        continue
                    carry.extend(data)
                    while len(carry) >= AUDIO_CHUNK:
                        enqueue_audio(bytes(carry[:AUDIO_CHUNK]))
                        del carry[:AUDIO_CHUNK]

            if not one_shot and sc.output_transcription and sc.output_transcription.text:
                if not decided:
                    pending_out += sc.output_transcription.text
                elif play:
                    await broadcast_json({"type": "transcript", "role": "model", "text": sc.output_transcription.text})

            if sc.turn_complete:
                if play:
                    tail = len(carry) - (len(carry) % 2)
                    if tail:
                        enqueue_audio(bytes(carry[:tail]))
                carry.clear()
                reply_complete = True
                if a_bytes:
                    print(f"[audio] Gemini sent {a_bytes / BYTES_PER_SEC:.1f}s of speech over {a_last - a_first:.1f}s, "
                          f"longest pause between its chunks {a_maxgap * 1000:.0f} ms")
                    a_bytes, a_maxgap = 0, 0.0
                if one_shot:
                    return
                if decided and play:
                    awake_until = time.monotonic() + FOLLOWUP_SECONDS
                await broadcast_json({"type": "turn_end"})
                turn_in = ""
                pending_out = ""
                decided = False
                play = True

        if not got_message:
            raise RuntimeError("Gemini Live session closed")


async def live_sender(session, q: asyncio.Queue):
    while True:
        kind, payload = await q.get()
        if kind == "audio":
            await session.send_realtime_input(
                audio=types.Blob(data=payload, mime_type="audio/pcm;rate=16000")
            )
        elif kind == "end":
            await session.send_realtime_input(audio_stream_end=True)
        else:
            await send_text(session, payload)


async def conversation_main():
    global live_in
    live_in = asyncio.Queue(maxsize=200)
    await broadcast_json({"type": "conversation_state", "active": True, "auto": AUTO_CONVERSATION})
    try:
        async with gemini_client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=build_live_config()) as session:
            sender = asyncio.create_task(live_sender(session, live_in))
            receiver = asyncio.create_task(pump_responses(session, one_shot=False))
            done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                t.result()  # re-raise any error
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(f"Conversation error: {e}")
        await broadcast_json({"type": "notice", "text": f"Conversation ended: {e}"})
    finally:
        live_in = None
        await flush_audio()
        await broadcast_json({"type": "conversation_state", "active": False, "auto": AUTO_CONVERSATION})


def start_conversation():
    global conv_task, last_conv_start
    if conv_task and not conv_task.done():
        return
    last_conv_start = time.monotonic()
    conv_task = asyncio.create_task(conversation_main())


async def conversation_supervisor():
    """Keep a Gemini session open while the robot is online (it listens on its own microphone)."""
    while True:
        await asyncio.sleep(2)
        running = conv_task is not None and not conv_task.done()
        if (AUTO_CONVERSATION and robot_ws is not None and not running
                and time.monotonic() - last_conv_start > 10):
            start_conversation()


def stop_conversation():
    if conv_task and not conv_task.done():
        conv_task.cancel()


def handle_mic(chunk: bytes, source: str = "web"):
    global last_mic_source
    if live_in is None or not chunk:
        return
    if HALF_DUPLEX and asyncio.get_running_loop().time() < play_clock + 0.5:
        return  # robot is speaking, don't let the mic hear it
    last_mic_source = source
    try:
        live_in.put_nowait(("audio", chunk))
    except asyncio.QueueFull:
        pass


def mic_end():
    """The robot's voice detector decided the sentence is over."""
    if live_in is None:
        return
    try:
        live_in.put_nowait(("end", b""))
    except asyncio.QueueFull:
        pass


async def speak_once(text: str):
    """One-shot speech when no conversation is running."""
    try:
        async with gemini_client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=build_live_config(search=False)) as session:
            await send_text(session, f"[READ ALOUD] {text}")
            await pump_responses(session, one_shot=True)
    except Exception as e:
        print(f"Audio streaming error: {e}")
        await broadcast_json({"type": "notice", "text": f"Voice error: {e}"})


# ---------------------------------------------------------------- vision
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
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text or "I could not describe the image."


async def handle_capture():
    global force_play
    if capture_lock.locked():
        return
    async with capture_lock:
        try:
            frame = latest_frame
            if not frame:
                await broadcast_json({"type": "vision_text", "text": "No camera frame available yet."})
                return
            try:
                text = await describe_image(frame)
            except Exception as e:
                print(f"Vision error: {e}")
                await broadcast_json({"type": "vision_text", "text": f"Vision error: {e}"})
                return
            await broadcast_json({"type": "vision_text", "text": text})
            if live_in is not None:  # conversation running: speak through the same session
                force_play = True  # a described image is always spoken, no wake word needed
                try:
                    live_in.put_nowait(("text", f"[READ ALOUD] {text}"))
                except asyncio.QueueFull:
                    pass
            else:
                await speak_once(text)
        finally:
            await broadcast_json({"type": "capture_done"})


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    player = asyncio.create_task(audio_player())
    supervisor = asyncio.create_task(conversation_supervisor())
    yield
    player.cancel()
    supervisor.cancel()
    stop_conversation()


app = FastAPI(lifespan=lifespan)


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
        await ws.send_text(json.dumps({
            "type": "conversation_state",
            "active": bool(conv_task and not conv_task.done()),
            "auto": AUTO_CONVERSATION,
        }))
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
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                handle_mic(msg["bytes"])
                continue
            raw = msg.get("text")
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = data.get("type")
            if kind == "capture_frame":
                spawn(handle_capture())  # don't block this socket's receive loop
            elif kind == "conversation":
                if data.get("action") == "start":
                    start_conversation()
                elif data.get("action") == "stop" and not AUTO_CONVERSATION:
                    stop_conversation()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Web socket error: {e}")
    finally:
        web_clients.discard(ws)
        if len(web_clients) == 0:
            if not (AUTO_CONVERSATION and robot_ws is not None):
                stop_conversation()  # nobody is listening any more
            if robot_ws:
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
    if AUTO_CONVERSATION:
        start_conversation()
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
                if data[0] == 0xA1:  # microphone audio from the robot (JPEG frames start with 0xFF)
                    handle_mic(data[1:], "robot")
                    continue
                latest_frame = data
                for client in list(web_clients):
                    try:
                        await client.send_bytes(data)
                    except Exception:
                        web_clients.discard(client)
                continue
            raw = msg.get("text")
            if raw:
                try:
                    m = json.loads(raw)
                except json.JSONDecodeError:
                    m = {}
                if m.get("type") == "mic_end":
                    mic_end()
    except Exception as e:
        print(f"Robot socket error: {e}")
    finally:
        # Only clean up if we're still the active robot connection
        # (a fast reconnect may already have replaced us).
        if robot_ws is ws:
            robot_ws = None
            latest_frame = None
            if AUTO_CONVERSATION and not web_clients:
                stop_conversation()
            await broadcast_json({"type": "robot_status", "online": False})