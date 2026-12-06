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
#define TEST_TONE_ON_BOOT 1

// --- SPEAKER VOLUME ---
// Software gain applied to the voice. 1.0 = unchanged. If the speaker is too quiet
// try 1.5 - 2.5; if it crackles/distorts on loud words, lower it.
const float VOLUME = 1.0f;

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
  config.xclk_freq_hz = 20000000;  // 20 MHz is the standard for OV3660
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 14;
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

// Apply software volume and write 16-bit mono PCM to the amp.
void playPcm(const uint8_t *data, size_t len) {
  static int16_t buf[512];
  size_t samples = len / 2;  // whole 16-bit samples only
  size_t done = 0;
  while (done < samples) {
    size_t n = samples - done;
    if (n > 512) n = 512;
    memcpy(buf, data + done * 2, n * 2);  // memcpy: payload may be unaligned
    if (VOLUME != 1.0f) {
      for (size_t i = 0; i < n; i++) {
        int32_t v = (int32_t)(buf[i] * VOLUME);
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        buf[i] = (int16_t)v;
      }
    }
    size_t written = 0;
    i2s_write(I2S_NUM_1, buf, n * 2, &written, pdMS_TO_TICKS(1000));
    done += n;
  }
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
      i2s_zero_dma_buffer(I2S_NUM_1);
      break;

    case WStype_TEXT: {
      StaticJsonDocument<256> doc;
      if (deserializeJson(doc, payload, length) == DeserializationError::Ok) {
        const char* msgType = doc["type"] | "";
        if (strcmp(msgType, "stream") == 0) {
          streamEnabled = doc["enabled"] | false;
          Serial.printf("[WS] stream %s\n", streamEnabled ? "ON" : "OFF");
        } else if (strcmp(msgType, "flush") == 0) {
          i2s_zero_dma_buffer(I2S_NUM_1);  // user interrupted: cut speech immediately
        } else if (strcmp(msgType, "capture_frame") == 0) {
          sendFrame();
        }
      }
      break;
    }

    case WStype_BIN:
      // Incoming 24 kHz 16-bit mono PCM from the cloud -> speaker
      playPcm(payload, length);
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

  webSocket.beginSSL(websocket_server, websocket_port, websocket_path);
  webSocket.onEvent(webSocketEvent);
  webSocket.setReconnectInterval(5000);
  webSocket.enableHeartbeat(15000, 3000, 2);  // keepalive through Render's proxy
}

void loop() {
  webSocket.loop();

  if (streamEnabled && webSocket.isConnected() &&
      (millis() - lastFrameTime >= frameIntervalMs)) {
    lastFrameTime = millis();
    sendFrame();
  }
}