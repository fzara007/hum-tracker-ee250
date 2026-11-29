// status_led.h -- onboard RGB LED status.
//   idle: off | sound heard recently: blue flashing | recording: solid green
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once
#include <stdbool.h>
#include <stdint.h>

void status_led_init(void);
// Call once per audio frame. now_ms = current time, last_sound_ms = last loud frame.
void status_led_update(bool recording, int64_t now_ms, int64_t last_sound_ms);
