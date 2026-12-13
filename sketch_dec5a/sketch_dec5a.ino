// Board settings (Arduino IDE):
//   Board: ESP32S3 Dev Module
//   Flash Size: 16MB
//   PSRAM: "OPI PSRAM"   <-- required for N16R8 (NOT Quad)
//   USB CDC On Boot: Enabled (for Serial output)

#include "esp_camera.h"
#include <WiFi.h>
#include <WebSocketsClient.h>
#include <ArduinoJson.h>
#include <driver/i2s.h>

// --- WIFI & RENDER BACKEND ---
const char* ssid = "Vivacom_FiberNet-B081";
const char* password = "CxNFKu4d7n";
const char* websocket_server = "cloud-ai-robot.onrender.com";
const int websocket_port = 443;
// Must match the ROBOT_TOKEN env var on Render (use "/ws/robot" if you leave auth off)
const char* websocket_path = "/ws/robot?token=31ecb3754d41ae11a25aaefd3a355e87";

// --- HARDWARE TEST ---
// 1 = play a 2-second 440 Hz tone right after boot (no Wi-Fi/cloud involved).
// Clean tone = amp, speaker and wiring are fine. Set back to 0 when done.
#define TEST_TONE_ON_BOOT 0   // test passed, leave off (set 1 to re-test the speaker)

// --- SPEAKER (settings from the working Jarvis robot, same speaker) ---
// The voice from Gemini is full-scale; a small speaker at full volume distorts and sounds garbled.
const float VOLUME = 0.90f;   // 35 %, same as SPEAKER_VOLUME 35 on the old robot
#define SPEAKER_HPF 1         // 1 = cut deep bass below ~240 Hz (less rattle on small speakers)

WebSocketsClient webSocket;
bool streamEnabled = false;
bool cameraOk = false;
unsigned long lastFrameTime = 0;
const unsigned long frameIntervalMs = 250;  // ~4 FPS; leaves CPU time for audio

// --- MAX98357A I2S AMP PINS ---
#define I2S_AMP_LRC  47
#define I2S_AMP_BCLK 48
#define I2S_AMP_DIN  14

// --- ESP32-S3 N16R8 CAM PINS ---
#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     15
#define SIOD_GPIO_NUM     4
#define SIOC_GPIO_NUM     5
#define Y9_GPIO_NUM       16
#define Y8_GPIO_NUM       17
#define Y7_GPIO_NUM       18
#define Y6_GPIO_NUM       12
#define Y5_GPIO_NUM       10
#define Y4_GPIO_NUM       8
#define Y3_GPIO_NUM       9
#define Y2_GPIO_NUM       11
#define VSYNC_GPIO_NUM    6
#define HREF_GPIO_NUM     7
#define PCLK_GPIO_NUM     13

// JPEG must start with FFD8 and contain FFD9 near the end
// (some frames carry a few padding bytes after the EOI marker).
bool isValidJpeg(camera_fb_t *fb) {
  if (!fb || fb->len < 500) return false;
  if (fb->buf[0] != 0xFF || fb->buf[1] != 0xD8) return false;
  size_t start = fb->len > 16 ? fb->len - 16 : 2;
  for (size_t i = fb->len - 1; i > start; i--) {
    if (fb->buf[i - 1] == 0xFF && fb->buf[i] == 0xD9) return true;
  }
  return false;
}

void setupCamera() {
  camera_config_t config = {};  // zero-init so no field is left as garbage
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  // IMPORTANT: keep 21 MHz. With 20 MHz the voice was garbled (the camera clock interfered
  // with the audio on this board); 21 MHz is clean. If you ever change it, re-test the sound.
  config.xclk_freq_hz = 21000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 8;
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;  // always return the newest frame

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed (0x%x). Check PSRAM = OPI PSRAM and ribbon cable.\n", err);
    cameraOk = false;
  } else {
    Serial.println("Camera initialized.");
    cameraOk = true;
  }
}

void setupI2SAMP() {
  i2s_config_t amp_config = {};
  amp_config.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  amp_config.sample_rate = 24000;
  amp_config.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  amp_config.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  amp_config.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  amp_config.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  amp_config.dma_buf_count = 8;
  amp_config.dma_buf_len = 1024;  // ~340 ms of audio buffered, rides out camera-frame sends
  amp_config.use_apll = false;
  amp_config.tx_desc_auto_clear = true;
  amp_config.fixed_mclk = 0;

  i2s_pin_config_t amp_pins = {};
  amp_pins.mck_io_num = I2S_PIN_NO_CHANGE;
  amp_pins.bck_io_num = I2S_AMP_BCLK;
  amp_pins.ws_io_num = I2S_AMP_LRC;
  amp_pins.data_out_num = I2S_AMP_DIN;
  amp_pins.data_in_num = I2S_PIN_NO_CHANGE;

  i2s_driver_install(I2S_NUM_1, &amp_config, 0, NULL);
  i2s_set_pin(I2S_NUM_1, &amp_pins);
  i2s_zero_dma_buffer(I2S_NUM_1);
}

// ---------------------------------------------------------------------------
// AUDIO PLAYBACK:  network -> ring buffer (PSRAM) -> playback task -> I2S
// The network can stall for a moment without the speaker noticing, and a reply
// only starts playing once a small cushion has been buffered.
// ---------------------------------------------------------------------------
#define AUDIO_RING_BYTES (192 * 1024)   // ~4 s of 24 kHz 16-bit mono
#define PREBUFFER_BYTES  19200          // 0.4 s cushion before a reply starts / after an underrun

unsigned long lastAudioMs = 0;          // when voice audio last arrived (camera pauses while talking)
static volatile uint32_t lastPacketMs = 0;
static uint8_t* ringBuf = nullptr;
static size_t ringSize = 0;
static size_t ringHead = 0, ringTail = 0;
static volatile size_t ringFill = 0;
static SemaphoreHandle_t ringLock = NULL;
static volatile bool audioFlushReq = false;

// stats, printed when a reply ends
static volatile uint32_t statUnderruns = 0, statMaxGapMs = 0;
static uint32_t statBytes = 0;

static size_t ringWrite(const uint8_t* d, size_t n) {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  size_t space = ringSize - ringFill;
  if (n > space) n = space;
  size_t first = ringSize - ringHead;
  if (first > n) first = n;
  memcpy(ringBuf + ringHead, d, first);
  memcpy(ringBuf, d + first, n - first);
  ringHead = (ringHead + n) % ringSize;
  ringFill += n;
  xSemaphoreGive(ringLock);
  return n;
}

static size_t ringRead(uint8_t* d, size_t n) {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  if (n > ringFill) n = ringFill;
  size_t first = ringSize - ringTail;
  if (first > n) first = n;
  memcpy(d, ringBuf + ringTail, first);
  memcpy(d + first, ringBuf, n - first);
  ringTail = (ringTail + n) % ringSize;
  ringFill -= n;
  xSemaphoreGive(ringLock);
  return n;
}

static void ringClear() {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  ringHead = ringTail = 0;
  ringFill = 0;
  xSemaphoreGive(ringLock);
}

// Called from the WebSocket callback with PCM from the cloud.
void audioEnqueue(const uint8_t* data, size_t len) {
  if (!ringBuf) return;
  uint32_t now = millis();
  if (lastPacketMs != 0 && now - lastPacketMs < 3000) {
    uint32_t gap = now - lastPacketMs;
    if (gap > statMaxGapMs) statMaxGapMs = gap;
  }
  lastPacketMs = now;
  lastAudioMs = now;
  len &= ~(size_t)1;  // whole 16-bit samples only
  size_t off = 0;
  uint32_t waitStart = millis();
  while (off < len) {
    off += ringWrite(data + off, len - off);
    if (off < len) {                              // buffer full: wait for the speaker to drain
      if (millis() - waitStart > 5000) break;     // speaker stuck, drop the rest
      vTaskDelay(pdMS_TO_TICKS(5));
    }
  }
}

// Silence the speaker right now (user interrupted, or connection lost).
void audioFlush() {
  ringClear();
  audioFlushReq = true;
  i2s_zero_dma_buffer(I2S_NUM_1);
}

void audioTask(void*) {
  static int16_t pcm[512];
  float hpX = 0, hpY = 0;
  bool playing = false;
  for (;;) {
    if (audioFlushReq) {
      audioFlushReq = false;
      playing = false;
      hpX = hpY = 0;
      statUnderruns = 0; statMaxGapMs = 0; statBytes = 0;
    }
    if (!playing) {
      size_t level = ringFill;
      bool enough = level >= PREBUFFER_BYTES;
      bool tail = level > 0 && (millis() - lastPacketMs > 150);  // short reply: play what we have
      if (!(enough || tail)) { vTaskDelay(pdMS_TO_TICKS(5)); continue; }
      playing = true;
    }
    size_t n = ringRead((uint8_t*)pcm, sizeof(pcm));
    if (n == 0) {
      if (millis() - lastPacketMs > 600) {          // nothing more is coming: the reply is over
        if (statBytes > 0) {
          Serial.printf("[audio] reply played: %.1f s | underruns: %u | longest wait between packets: %u ms | WiFi %d dBm\n",
                        statBytes / 48000.0f, (unsigned)statUnderruns, (unsigned)statMaxGapMs, WiFi.RSSI());
        }
        statBytes = 0; statUnderruns = 0; statMaxGapMs = 0;
      } else {
        statUnderruns++;                            // data was late: re-buffer before continuing
      }
      playing = false;
      continue;
    }
    size_t samples = n / 2;
    for (size_t i = 0; i < samples; i++) {
      float x = (float)pcm[i];
#if SPEAKER_HPF
      float hp = 0.94f * (hpY + x - hpX);           // one-pole high-pass, ~240 Hz at 24 kHz
      hpX = x; hpY = hp; x = hp;
#endif
      x *= VOLUME;
      if (x > 32767.0f) x = 32767.0f;
      if (x < -32768.0f) x = -32768.0f;
      pcm[i] = (int16_t)x;
    }
    size_t written = 0;
    i2s_write(I2S_NUM_1, pcm, n, &written, portMAX_DELAY);
    statBytes += n;
  }
}

void startAudioTask() {
  ringLock = xSemaphoreCreateMutex();
  ringSize = AUDIO_RING_BYTES;
  ringBuf = (uint8_t*)ps_malloc(ringSize);
  if (!ringBuf) {
    ringSize = 32 * 1024;
    ringBuf = (uint8_t*)malloc(ringSize);
    Serial.println("No PSRAM for the audio buffer, using 32 KB (check Tools > PSRAM = OPI PSRAM)");
  }
  xTaskCreatePinnedToCore(audioTask, "audio", 6144, NULL, 3, NULL, 1);
}

// 2 seconds of a clean 440 Hz sine at 24 kHz, same I2S path as the voice.
void playTestTone() {
  const float inc = 2.0f * PI * 440.0f / 24000.0f;
  static int16_t buf[480];  // 20 ms
  float phase = 0;
  for (int blk = 0; blk < 100; blk++) {
    for (int i = 0; i < 480; i++) {
      buf[i] = (int16_t)(sinf(phase) * 8000);
      phase += inc;
      if (phase > 2.0f * PI) phase -= 2.0f * PI;
    }
    size_t written = 0;
    i2s_write(I2S_NUM_1, buf, sizeof(buf), &written, portMAX_DELAY);
  }
  i2s_zero_dma_buffer(I2S_NUM_1);
}

void sendFrame() {
  if (!cameraOk) return;

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Camera capture failed");
    return;
  }

  if (!isValidJpeg(fb)) {
    Serial.printf("Dropped malformed frame (len %u)\n", (unsigned)fb->len);
    esp_camera_fb_return(fb);
    return;
  }

  if (webSocket.isConnected()) {
    webSocket.sendBIN(fb->buf, fb->len);
  }
  esp_camera_fb_return(fb);  // always return the buffer
}

void webSocketEvent(WStype_t type, uint8_t *payload, size_t length) {
  switch (type) {
    case WStype_CONNECTED:
      Serial.println("[WS] Connected to Render!");
      break;

    case WStype_DISCONNECTED:
      Serial.println("[WS] Disconnected");
      streamEnabled = false;
      audioFlush();
      break;

    case WStype_TEXT: {
      StaticJsonDocument<256> doc;
      if (deserializeJson(doc, payload, length) == DeserializationError::Ok) {
        const char* msgType = doc["type"] | "";
        if (strcmp(msgType, "stream") == 0) {
          streamEnabled = doc["enabled"] | false;
          Serial.printf("[WS] stream %s\n", streamEnabled ? "ON" : "OFF");
        } else if (strcmp(msgType, "flush") == 0) {
          audioFlush();  // user interrupted: cut speech immediately
        } else if (strcmp(msgType, "capture_frame") == 0) {
          sendFrame();
        }
      }
      break;
    }

    case WStype_BIN:
      // Incoming 24 kHz 16-bit mono PCM from the cloud -> speaker
      audioEnqueue(payload, length);
      break;

    default:
      break;
  }
}

void setup() {
  Serial.begin(115200);

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  WiFi.setSleep(false);  // prevents lag/drops from Wi-Fi power saving
  Serial.println("\nWi-Fi connected.");

  setupCamera();
  setupI2SAMP();
#if TEST_TONE_ON_BOOT
  Serial.println("Playing test tone...");
  playTestTone();
#endif
  startAudioTask();

  webSocket.beginSSL(websocket_server, websocket_port, websocket_path);
  webSocket.onEvent(webSocketEvent);
  webSocket.setReconnectInterval(5000);
  webSocket.enableHeartbeat(15000, 3000, 2);  // keepalive through Render's proxy
}

void loop() {
  webSocket.loop();

  // No camera frames while the robot is talking: sending a JPEG blocks the loop and causes gaps in the voice.
  if (streamEnabled && webSocket.isConnected() &&
      (millis() - lastAudioMs > 600) &&
      (millis() - lastFrameTime >= frameIntervalMs)) {
    lastFrameTime = millis();
    sendFrame();
  }
}