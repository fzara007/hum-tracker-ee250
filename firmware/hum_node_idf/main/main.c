// main.c -- hum-tracker sensor node (ESP32-S3-DevKitC-1 + INMP441), ESP-IDF version.
//
// The audio task (core 1) reads 32 ms frames from the I2S microphone, runs the
// on-board voice detector, and decides when a clip starts and ends:
//   * voice-like frames raise a leaky score; at TRIGGER_SCORE a clip starts and the
//     ~0.5 s pre-roll ring buffer is sent first so the phrase isn't cut off
//   * the clip ends when, over the last ~1.5 s, fewer than STOP_MIN_ACTIVE frames sounded
//     like YOU (voice-like and within CONTINUE_DROP_DB of your level), or at 15 s total
// Frames go to the network task through a queue (uplink.c), so WiFi hiccups never
// make the microphone's DMA buffers overflow.
// LED: blue flashes while it hears sound, solid green while recording.
//
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#include <math.h>
#include <string.h>
#include "app_config.h"
#include "status_led.h"
#include "uplink.h"
#include "voice_detect.h"
#include "wifi_station.h"
#include "driver/i2s_std.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"

static const char *TAG = "main";

static i2s_chan_handle_t s_rx;
static int32_t s_raw[FRAME];
static int16_t s_pcm[FRAME];
static int16_t s_preroll[PREROLL_FRAMES][FRAME];

static int64_t now_ms(void) { return esp_timer_get_time() / 1000; }

static void mic_init(void)
{
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan.dma_desc_num = 8;            // 8 x 512 samples = ~256 ms of DMA buffering
    chan.dma_frame_num = FRAME;
    ESP_ERROR_CHECK(i2s_new_channel(&chan, NULL, &s_rx));

    i2s_std_config_t std = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_SCK_GPIO,
            .ws = I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din = I2S_SD_GPIO,
            .invert_flags = {0},
        },
    };
    std.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;   // L/R tied to GND. Only zeros? try I2S_STD_SLOT_RIGHT.
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx, &std));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx));
    ESP_LOGI(TAG, "INMP441 on WS=%d SCK=%d SD=%d, %d Hz", I2S_WS_GPIO, I2S_SCK_GPIO, I2S_SD_GPIO, SAMPLE_RATE);
}

// 2nd-order Butterworth high-pass (RBJ biquad). Removes DC and low-frequency rumble
// (desk vibration, fans, building noise) that otherwise dominates the loudness
// measurement, while leaving the voice band untouched.
static float hp_b0, hp_b1, hp_b2, hp_a1, hp_a2;
static void highpass_init(void)
{
    float w0 = 2.0f * (float)M_PI * HIGHPASS_HZ / SAMPLE_RATE;
    float alpha = sinf(w0) / (2.0f * 0.7071f);
    float a0 = 1.0f + alpha;
    hp_b0 = (1.0f + cosf(w0)) / 2.0f / a0;
    hp_b1 = -(1.0f + cosf(w0)) / a0;
    hp_b2 = hp_b0;
    hp_a1 = -2.0f * cosf(w0) / a0;
    hp_a2 = (1.0f - alpha) / a0;
}

// Read one frame, convert the INMP441's 24-in-32-bit samples to 16-bit, and high-pass it.
static bool read_frame(void)
{
    static float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    size_t got = 0;
    if (i2s_channel_read(s_rx, s_raw, sizeof(s_raw), &got, portMAX_DELAY) != ESP_OK || got != sizeof(s_raw))
        return false;
    for (int i = 0; i < FRAME; i++) {
        float x = (float)(s_raw[i] >> GAIN_SHIFT);
        float y = hp_b0 * x + hp_b1 * x1 + hp_b2 * x2 - hp_a1 * y1 - hp_a2 * y2;
        x2 = x1; x1 = x;
        y2 = y1; y1 = y;
        if (y > 32767) y = 32767;
        if (y < -32768) y = -32768;
        s_pcm[i] = (int16_t)y;
    }
    return true;
}

static void audio_task(void *arg)
{
    int preroll_head = 0, preroll_count = 0;
    int voice_score = 0, clip_frames = 0, dropped = 0;
    bool me_window[STOP_WINDOW_FRAMES];   // ring buffer: was each recent frame "you"?
    int me_head = 0, me_count = 0;
    bool recording = false;
    float clip_level_db = -90.0f;    // running estimate of YOUR level during a clip
    int64_t last_sound = -10000, last_level = 0;
    vd_result_t vd = {0};

    for (;;) {
        if (!read_frame()) continue;
        vd = voice_detect_frame(s_pcm, recording);
        int64_t t = now_ms();
        if (vd.loud) last_sound = t;

        if (!recording) {
            memcpy(s_preroll[preroll_head], s_pcm, sizeof(s_pcm));
            preroll_head = (preroll_head + 1) % PREROLL_FRAMES;
            if (preroll_count < PREROLL_FRAMES) preroll_count++;

            // leaky score: brief gaps between syllables don't reset it
            voice_score = vd.voice_like ? voice_score + 1 : (voice_score > 0 ? voice_score - 1 : 0);
            if (voice_score >= TRIGGER_SCORE && wifi_is_connected() && uplink_clip_begin()) {
                ESP_LOGI(TAG, "voice detected (%.1f dB, floor %.1f dB) -> recording", vd.rms_db, vd.noise_db);
                int start = (preroll_head - preroll_count + PREROLL_FRAMES) % PREROLL_FRAMES;
                for (int i = 0; i < preroll_count; i++)
                    if (!uplink_clip_frame(s_preroll[(start + i) % PREROLL_FRAMES])) dropped++;
                recording = true;
                clip_level_db = vd.rms_db;
                clip_frames = preroll_count;
                for (int i = 0; i < STOP_WINDOW_FRAMES; i++) me_window[i] = true;   // start "full"
                me_head = 0;
                me_count = STOP_WINDOW_FRAMES;
                dropped = 0;
            }
        } else {
            if (!uplink_clip_frame(s_pcm)) dropped++;
            clip_frames++;
            // A frame is "you" if it's voice-like AND within CONTINUE_DROP_DB of your level.
            // Your level rises quickly with your loud frames and decays slowly (~3 dB/s), so
            // it stays anchored to your voice instead of sinking toward the background.
            bool still_me = vd.voice_like && vd.rms_db > clip_level_db - CONTINUE_DROP_DB;
            if (still_me && vd.rms_db > clip_level_db) clip_level_db = 0.7f * clip_level_db + 0.3f * vd.rms_db;
            else                                       clip_level_db -= 0.1f;

            // Sliding window over the last ~1.5 s: count how many frames were "you".
            me_count += (still_me ? 1 : 0) - (me_window[me_head] ? 1 : 0);
            me_window[me_head] = still_me;
            me_head = (me_head + 1) % STOP_WINDOW_FRAMES;

            const char *why = NULL;
            if (uplink_clip_failed())                 why = "server unreachable/closed";
            else if (me_count < STOP_MIN_ACTIVE)      why = "you stopped";
            else if (clip_frames >= MAX_CLIP_FRAMES)  why = "max length";
            if (why) {
                uplink_clip_end();
                recording = false;
                voice_score = 0;
                preroll_count = 0;
                ESP_LOGI(TAG, "clip ended (%s): %.1f s, %d frames dropped",
                         why, clip_frames * (float)FRAME / SAMPLE_RATE, dropped);
            }
        }

#if DEBUG_LEVELS
        static int64_t last_dbg = 0;
        if (t - last_dbg >= 250) {
            last_dbg = t;
            if (recording)
                ESP_LOGI(TAG, "lvl %.1f dB  your level %.1f dB (counts if > %.1f)  you in last 1.5 s: %d/%d (stops below %d)  RECORDING",
                         vd.rms_db, clip_level_db, clip_level_db - CONTINUE_DROP_DB,
                         me_count, STOP_WINDOW_FRAMES, STOP_MIN_ACTIVE);
            else
                ESP_LOGI(TAG, "lvl %.1f dB  floor %.1f dB  (+%.1f, need +%.1f)  band %.2f (need %.2f)  score %d/%d  %s",
                         vd.rms_db, vd.noise_db, vd.rms_db - vd.noise_db, LOUDNESS_MARGIN_DB,
                         vd.band_ratio, VOICE_BAND_RATIO, voice_score, TRIGGER_SCORE,
                         vd.voice_like ? "voice" : "idle");
        }
#endif
        status_led_update(recording, t, last_sound);
        if (t - last_level >= LEVEL_PUBLISH_MS) {
            last_level = t;
            uplink_publish_level(vd.rms_db, vd.noise_db, recording);
        }
    }
}

void app_main(void)
{
    esp_err_t err = nvs_flash_init();              // WiFi needs NVS
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    status_led_init();
    voice_detect_init();
    highpass_init();
    wifi_connect_start();
    wifi_wait_connected();
    uplink_start();
    mic_init();

    // Audio on core 1, away from the WiFi stack on core 0. High priority so the
    // DMA buffers are always drained on time.
    xTaskCreatePinnedToCore(audio_task, "audio", 6144, NULL, 10, NULL, 1);
    ESP_LOGI(TAG, "listening...");
}
