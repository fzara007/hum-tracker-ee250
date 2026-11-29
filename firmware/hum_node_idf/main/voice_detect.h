// voice_detect.h -- per-frame "does this sound like a voice?" test.
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    float rms_db;        // frame loudness, dBFS
    float noise_db;      // current adaptive noise floor, dBFS
    float band_ratio;    // share of 100-4000 Hz energy that's in 100-1000 Hz
    bool  loud;          // rms_db > noise_db + LOUDNESS_MARGIN_DB
    bool  voice_like;    // loud AND band_ratio >= VOICE_BAND_RATIO
} vd_result_t;

void voice_detect_init(void);
// Analyze one FRAME of 16-bit samples. `recording` freezes the noise floor so
// singing doesn't get learned as "background".
vd_result_t voice_detect_frame(const int16_t *pcm, bool recording);
