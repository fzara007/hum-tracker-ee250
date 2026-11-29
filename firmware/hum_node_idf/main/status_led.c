// status_led.c -- drives the DevKitC-1's WS2812 LED through the led_strip component (RMT).
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#include "status_led.h"
#include "app_config.h"
#include "esp_log.h"
#include "led_strip.h"

static const char *TAG = "led";
static led_strip_handle_t s_strip;
static uint32_t s_last_color = 0xFFFFFFFF;   // only talk to the LED when the color changes

static void set_rgb(uint8_t r, uint8_t g, uint8_t b)
{
    uint32_t c = ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
    if (!s_strip || c == s_last_color) return;
    s_last_color = c;
    led_strip_set_pixel(s_strip, 0, r, g, b);
    led_strip_refresh(s_strip);
}

void status_led_init(void)
{
    led_strip_config_t strip_cfg = {
        .strip_gpio_num = RGB_LED_GPIO,
        .max_leds = 1,
        .led_model = LED_MODEL_WS2812,   // color order defaults to GRB (works with led_strip 2.x and 3.x)
    };
    led_strip_rmt_config_t rmt_cfg = {
        .resolution_hz = 10 * 1000 * 1000,   // 10 MHz
    };
    esp_err_t err = led_strip_new_rmt_device(&strip_cfg, &rmt_cfg, &s_strip);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "LED init failed on GPIO %d: %s", RGB_LED_GPIO, esp_err_to_name(err));
        s_strip = NULL;
        return;
    }
    set_rgb(0, 0, 0);
    ESP_LOGI(TAG, "RGB LED on GPIO %d (if it stays dark, try 48 in app_config.h)", RGB_LED_GPIO);
}

void status_led_update(bool recording, int64_t now_ms, int64_t last_sound_ms)
{
    bool hearing = (now_ms - last_sound_ms) < 300;
    bool flash_on = ((now_ms / 125) % 2) == 0;      // toggles every 125 ms (~4 Hz)
    if (recording)                set_rgb(0, LED_BRIGHTNESS, 0);   // green
    else if (hearing && flash_on) set_rgb(0, 0, LED_BRIGHTNESS);   // blue flash
    else                          set_rgb(0, 0, 0);
}
