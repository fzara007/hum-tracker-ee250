// voice_detect.c -- edge processing on the ESP32-S3.
//
// For each 32 ms frame:
//   1. RMS loudness in dBFS.
//   2. Hann window + 512-point radix-2 FFT (bin width 31.25 Hz).
//   3. Energy ratio: 100-1000 Hz (where hummed/sung pitch and vowels live) over
//      100-4000 Hz. Claps, fans and keyboard taps are broadband -> low ratio.
//   4. Voice-like = loud vs. the adaptive noise floor AND voice-band dominated.
// The noise floor is learned from every frame during a ~1.5 s calibration at boot,
// then tracked with an exponential moving average while idle (fast for non-voice
// frames, very slow for voice-like ones) and frozen while recording.
//
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#include <math.h>
#include "voice_detect.h"
#include "app_config.h"

static float s_re[FRAME], s_im[FRAME], s_hann[FRAME];
static float s_noise_db = -60.0f;
static uint32_t s_frames = 0;

static void fft(float *xr, float *xi, int n)
{
    for (int i = 1, j = 0; i < n; i++) {           // bit-reversal permutation
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = xr[i]; xr[i] = xr[j]; xr[j] = t;
            t = xi[i]; xi[i] = xi[j]; xi[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {        // butterflies
        float ang = -2.0f * (float)M_PI / len;
        float wr = cosf(ang), wi = sinf(ang);
        for (int i = 0; i < n; i += len) {
            float cr = 1.0f, ci = 0.0f;
            for (int k = 0; k < len / 2; k++) {
                int a = i + k, b = i + k + len / 2;
                float tr = xr[b] * cr - xi[b] * ci;
                float ti = xr[b] * ci + xi[b] * cr;
                xr[b] = xr[a] - tr; xi[b] = xi[a] - ti;
                xr[a] += tr;        xi[a] += ti;
                float ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
    }
}

void voice_detect_init(void)
{
    for (int i = 0; i < FRAME; i++)
        s_hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / (FRAME - 1)));
}

vd_result_t voice_detect_frame(const int16_t *pcm, bool recording)
{
    vd_result_t r = {0};
    double sum_sq = 0;
    for (int i = 0; i < FRAME; i++) {
        float s = pcm[i] / 32768.0f;
        sum_sq += s * s;
        s_re[i] = s * s_hann[i];
        s_im[i] = 0;
    }
    r.rms_db = 20.0f * log10f(sqrtf((float)(sum_sq / FRAME)) + 1e-9f);

    fft(s_re, s_im, FRAME);
    const int b100 = 3, b1000 = 32, b4000 = 128;    // 31.25 Hz per bin
    double voice_e = 0, total_e = 0;
    for (int k = b100; k <= b4000; k++) {
        double p = (double)s_re[k] * s_re[k] + (double)s_im[k] * s_im[k];
        total_e += p;
        if (k <= b1000) voice_e += p;
    }
    r.band_ratio = total_e > 0 ? (float)(voice_e / total_e) : 0.0f;

    if (s_frames < CALIBRATION_FRAMES) {
        // Calibration (first ~1.5 s after boot): learn the room from EVERY frame and
        // never trigger. Without this, a room louder than the starting floor would
        // look like nonstop "voice" and the floor could never catch up.
        float alpha = s_frames == 0 ? 1.0f : 0.15f;
        s_noise_db = (1 - alpha) * s_noise_db + alpha * r.rms_db;
        s_frames++;
        r.noise_db = s_noise_db;
        return r;   // loud / voice_like stay false
    }

    r.loud = r.rms_db > s_noise_db + LOUDNESS_MARGIN_DB;
    r.voice_like = r.loud && r.band_ratio >= VOICE_BAND_RATIO;

    if (!recording) {
        // Non-voice frames move the floor normally. Voice-like frames move it very
        // slowly, so a steady background (fan, AC) that sounds "voice-like" is
        // absorbed within ~20 s, while a real hum triggers a clip long before that.
        float alpha = r.voice_like ? 0.002f : 0.02f;
        s_noise_db = (1 - alpha) * s_noise_db + alpha * r.rms_db;
        if (s_noise_db < -80.0f) s_noise_db = -80.0f;
    }
    s_frames++;
    r.noise_db = s_noise_db;
    return r;
}
