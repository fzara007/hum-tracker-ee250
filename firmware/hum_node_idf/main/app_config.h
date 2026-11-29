// app_config.h -- pins and tunable parameters for the hum-tracker node.
//
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once

// ---- INMP441 microphone (I2S) ----
// VDD -> 3.3V, GND -> GND, L/R -> GND (left channel)
// Don't use GPIO 26-37 on the ESP32-S3: they're wired to the flash/PSRAM chips.
#define I2S_WS_GPIO        4
#define I2S_SCK_GPIO       5
#define I2S_SD_GPIO        6

// ---- Onboard addressable RGB LED ----
// DevKitC-1 v1.1 = GPIO 38, v1.0 = GPIO 48 (check the label under the board).
#define RGB_LED_GPIO       48
#define LED_BRIGHTNESS     40      // 0-255

// ---- Audio ----
#define SAMPLE_RATE        16000
#define FRAME              512     // samples per frame = 32 ms; power of 2 for the FFT
#define GAIN_SHIFT         14      // INMP441 gives 24-bit data in 32-bit slots. Lower = louder.
#define HIGHPASS_HZ        100.0f  // removes rumble/vibration below this (your voice is ~270 Hz);
                                   // without it, low-frequency noise hides when you stop singing

// ---- Voice detection / clip control ----
#define PREROLL_FRAMES     16      // ~0.5 s of audio kept from before the trigger
#define TRIGGER_SCORE      6       // leaky count of voice frames that starts a clip (~0.3 s)
#define STOP_WINDOW_FRAMES 47      // look at the last ~1.5 s of frames ...
#define STOP_MIN_ACTIVE    12      // ... and end the clip if fewer than this many sounded like you
                                   // (12/47 = ~25%). Brief background spikes can't keep it going.
#define CONTINUE_DROP_DB   9.0f    // a frame only "sounds like you" if it's voice-like AND within this
                                   // many dB of your level in the clip (held near your loud parts)
#define MAX_CLIP_FRAMES    469     // ~15 s maximum clip
#define LOUDNESS_MARGIN_DB 8.0f    // frame must be this far above the noise floor (tuned on real clips)
#define VOICE_BAND_RATIO   0.50f   // share of 100-4000 Hz energy that must be in 100-1000 Hz
#define CALIBRATION_FRAMES 47      // ~1.5 s after boot spent learning the room's noise (stay quiet)

// Set to 1 to print the detector's numbers 4x per second while tuning, e.g.
//   lvl -31.2 dB  floor -38.0 dB  (+6.8, need +10.0)  band 0.62 (need 0.50)  score 3/10  idle
#define DEBUG_LEVELS       1

// ---- Networking ----
#define UPLINK_QUEUE_LEN   48      // frames buffered between the audio and network tasks (~1.5 s)
#define LEVEL_PUBLISH_MS   2000    // how often to publish the mic level on hum/level
