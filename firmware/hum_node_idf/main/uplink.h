// uplink.h -- everything that leaves the board over the network.
//   * Audio clips: raw TCP socket to the server, sent from a separate task so a slow
//     network never stalls the microphone (producer/consumer through a FreeRTOS queue).
//   * Mic level + status: MQTT (esp-mqtt).
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once
#include <stdbool.h>
#include <stdint.h>

void uplink_start(void);

// Clip streaming (called from the audio task; never blocks).
bool uplink_clip_begin(void);                  // opens a new clip
bool uplink_clip_frame(const int16_t *pcm);    // false = queue full, frame dropped
void uplink_clip_end(void);
bool uplink_clip_failed(void);                 // true if the server connection failed/closed

// Live level on hum/level (non-blocking).
void uplink_publish_level(float rms_db, float noise_db, bool recording);
