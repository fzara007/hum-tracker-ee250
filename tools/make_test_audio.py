"""Generate synthetic test clips so the pipeline can be tested with no microphone:
  hum_twinkle.wav       "Twinkle Twinkle" hummed (smooth, few harmonics above 3 kHz)
  hum_twinkle_key2.wav  same tune, 3 semitones higher and 10% faster (tests key/tempo invariance)
  sing_twinkle.wav      same tune with brighter tone + consonant noise bursts
  hum_other.wav         a different melody (should NOT match Twinkle)
  speech.wav            gliding pitch syllables, like talking
  noise.wav             fan-like broadband noise
These are crude stand-ins: tune thresholds on real recordings before the demo.

    python tools/make_test_audio.py data/test_audio

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
rng = np.random.default_rng(0)

TWINKLE = [(60, .5), (60, .5), (67, .5), (67, .5), (69, .5), (69, .5), (67, 1),
           (65, .5), (65, .5), (64, .5), (64, .5), (62, .5), (62, .5), (60, 1)]
OTHER = [(64, .4), (62, .4), (60, .4), (62, .4), (64, .4), (64, .4), (64, .8),
         (62, .4), (62, .4), (62, .8), (64, .4), (67, .4), (67, .8)]


def tone(midi_notes, bright=False, shift=0, speed=1.0):
    out = []
    for m, d in midi_notes:
        d = d / speed
        n = int(d * SR)
        t = np.arange(n) / SR
        f = 440 * 2 ** ((m + shift - 69) / 12) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))  # light vibrato
        phase = 2 * np.pi * np.cumsum(f) / SR
        harmonics = range(1, 16 if bright else 5)
        x = sum((0.05 ** (k - 1) if not bright else 0.8 ** (k - 1)) * np.sin(k * phase) for k in harmonics)   # hum: weak upper harmonics (closed mouth)
        env = np.minimum(1, np.minimum(t / 0.03, (d - t) / 0.05))
        x = x * env
        if bright:   # consonant at the start of each syllable
            burst = int(0.05 * SR)
            x[:burst] += rng.normal(0, 0.6, burst) * np.hanning(burst)
        out.append(x)
        out.append(np.zeros(int(0.04 * SR)))
    return np.concatenate(out)


def speech(seconds=5):
    """Talking-like: short gliding syllables separated by unvoiced consonants."""
    out = []
    while sum(map(len, out)) < seconds * SR:
        d = rng.uniform(0.12, 0.25)
        n = int(d * SR)
        t = np.arange(n) / SR
        f0 = rng.uniform(110, 160) * (1 + rng.uniform(-0.4, 0.4) * t / d)   # gliding pitch
        phase = 2 * np.pi * np.cumsum(f0) / SR
        x = sum(0.7 ** (k - 1) * np.sin(k * phase) for k in range(1, 12)) * np.hanning(n)
        c = int(rng.uniform(0.08, 0.16) * SR)                                # consonant
        out += [rng.normal(0, 0.4, c) * np.hanning(c), x, np.zeros(int(rng.uniform(0.05, 0.15) * SR))]
    return np.concatenate(out)


def save(path, x):
    x = np.concatenate([np.zeros(SR // 4), x, np.zeros(SR // 4)])
    x = x / np.max(np.abs(x)) * 0.5 + rng.normal(0, 0.002, len(x))   # add a quiet noise floor
    sf.write(path, x.astype(np.float32), SR)
    print("wrote", path)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/test_audio")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "hum_twinkle.wav", tone(TWINKLE))
    save(out / "hum_twinkle_key2.wav", tone(TWINKLE[:10], shift=3, speed=1.1))
    save(out / "sing_twinkle.wav", tone(TWINKLE, bright=True))
    save(out / "hum_other.wav", tone(OTHER))
    save(out / "speech.wav", speech())
    save(out / "noise.wav", rng.normal(0, 1, 4 * SR))
