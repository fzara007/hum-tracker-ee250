"""Signal processing and classification for one audio clip.

Pipeline for each clip:
  1. High-pass filter at 100 Hz (removes rumble / DC; matches the ESP32 filter).
  2. Frame-level loudness -> which frames are "active" (10 dB above the clip's noise floor).
  3. pYIN pitch tracking (librosa.pyin) -> fundamental frequency per frame.
  4. Features:
       voiced_ratio   share of active frames that have a clear pitch
       note_coverage  share of voiced time spent on *held notes* (pitch steady within
                      ~1 semitone for >=~190 ms). Singing/humming hold notes; speech glides.
       formant_ratio  share of 1-3 kHz energy during pitched frames. Open-mouth singing
                      has vowel formants there; closed-mouth humming suppresses them.
                      (Replaced hf_ratio, 3-8 kHz, which overlapped on real recordings.)
       hf_ratio       share of energy in 3-8 kHz (still logged, no longer used to decide).
       burst_rate     consonant-like bursts per second (unvoiced, high-frequency frames
                      between voiced ones). Lyrics produce them; humming doesn't.
  5. Multi-condition rule -> noise / speech / humming / singing.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import numpy as np
import librosa
import scipy.signal as ss

from . import config as C


def load_audio(path):
    y, _ = librosa.load(path, sr=C.SR, mono=True)
    return y


def highpass(y, cutoff=100):   # matches the ESP32 filter; removes rumble below the voice
    sos = ss.butter(4, cutoff, "highpass", fs=C.SR, output="sos")
    return ss.sosfilt(sos, y)


def _held_note_mask(midi, voiced, max_step=0.15, min_len=None, max_range=1.2):
    """Mark frames that belong to a held note.

    A held note = run of consecutive voiced frames where pitch changes by less than
    `max_step` semitones per frame, lasts >= `min_len` frames, and spans less than
    `max_range` semitones overall (allows a little vibrato).
    """
    min_len = min_len or C.HELD_NOTE_MIN_FRAMES
    mask = np.zeros_like(voiced)
    n = len(midi)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i + 1
        while j < n and voiced[j] and abs(midi[j] - midi[j - 1]) < max_step:
            j += 1
        seg = midi[i:j]
        if (j - i) >= min_len and (seg.max() - seg.min()) < max_range:
            mask[i:j] = True
        i = j
    return mask


def _frame_analysis(y):
    """Per-frame arrays for a whole clip (pitch, loudness, spectrum). Computed once."""
    y = highpass(y)
    rms = librosa.feature.rms(y=y, frame_length=C.FRAME, hop_length=C.HOP)[0]
    rms_db = 20 * np.log10(rms + 1e-10)
    noise_db = np.percentile(rms_db, 10)
    active = rms_db > max(noise_db + 10, -60)

    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=C.FMIN_HZ, fmax=C.FMAX_HZ, sr=C.SR,
        frame_length=C.FRAME * 2, hop_length=C.HOP,
    )
    S = np.abs(librosa.stft(y, n_fft=C.FRAME, hop_length=C.HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=C.SR, n_fft=C.FRAME)

    n = min(len(rms_db), len(f0), S.shape[1])
    active, f0, voiced_flag, S = active[:n], f0[:n], voiced_flag[:n], S[:, :n]
    voiced = voiced_flag & active & ~np.isnan(f0)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), 0.0)

    hf_band = S[freqs >= 3000].sum(axis=0)
    total_band = S[freqs >= 80].sum(axis=0) + 1e-12
    formant_band = S[(freqs >= 1000) & (freqs < 3000)].sum(axis=0)
    return {
        "duration_s": len(y) / C.SR, "n": n, "active": active, "voiced": voiced, "f0": f0,
        "midi": midi, "held": _held_note_mask(midi, voiced),
        "hf_band": hf_band, "total_band": total_band, "formant_band": formant_band,
    }


def _summarize(fa, lo=0, hi=None):
    """Features for frames [lo, hi) of a frame analysis. Returns (features, contour)."""
    hi = fa["n"] if hi is None else hi
    sl = slice(lo, hi)
    active, voiced, held = fa["active"][sl], fa["voiced"][sl], fa["held"][sl]
    hf_band, total_band, formant_band = fa["hf_band"][sl], fa["total_band"][sl], fa["formant_band"][sl]
    f0, midi = fa["f0"][sl], fa["midi"][sl]

    n_active = int(active.sum())
    active_s = n_active * C.HOP / C.SR
    voiced_ratio = voiced.sum() / max(n_active, 1)
    note_coverage = held.sum() / max(voiced.sum(), 1)
    hf_ratio = float(hf_band[active].sum() / total_band[active].sum()) if n_active else 0.0
    # Vowel-formant energy: share of 1-3 kHz energy during pitched frames. Open-mouth
    # singing has vowel resonances (formants) here; closed-mouth humming suppresses them.
    formant_ratio = float(formant_band[voiced].sum() / total_band[voiced].sum()) if voiced.any() else 0.0

    # consonant bursts: rising edges of (active, unvoiced, mostly high-frequency) frames
    burst = active & ~voiced & (hf_band / total_band > 0.3)
    bursts = int(np.sum(burst[1:] & ~burst[:-1]))
    burst_rate = bursts / max(active_s, 1e-6)

    feats = {
        "duration_s": round(fa["duration_s"], 2),
        "active_s": round(active_s, 2),
        "voiced_ratio": round(float(voiced_ratio), 3),
        "note_coverage": round(float(note_coverage), 3),
        "hf_ratio": round(hf_ratio, 4),
        "formant_ratio": round(formant_ratio, 4),
        "burst_rate": round(float(burst_rate), 2),
        "pitch_median_hz": round(float(np.median(f0[voiced])), 1) if voiced.any() else 0.0,
        "segment_start_s": round(lo * C.HOP / C.SR, 2),
        "segment_s": round((hi - lo) * C.HOP / C.SR, 2),
    }
    return feats, midi[voiced]


def extract_features(y):
    """Whole-clip features. Return (features dict, pitch contour in MIDI semitones)."""
    return _summarize(_frame_analysis(y))


def _is_musical(feats):
    return (feats["active_s"] >= C.MIN_ACTIVE_S
            and feats["voiced_ratio"] >= C.MIN_VOICED_RATIO
            and feats["note_coverage"] >= C.MIN_NOTE_COVERAGE)


def analyze_clip(y):
    """Classify a clip, looking inside it for a musical section if needed.

    If the whole clip counts as music, classify the whole clip. If not, it may be a
    clip that started on background noise or talking (a false trigger) where the
    humming/singing only began later, and averaging over the whole clip hid it. Then:
    slide a 2 s window (0.25 s steps) over the clip, merge the windows that are clearly
    musical (stricter SEGMENT_* thresholds), trim the longest section to its first and
    last held note, and if it's >= MIN_SEGMENT_S, classify and identify just that
    section. Otherwise report the whole-clip result. Returns (kind, features, contour).
    """
    fa = _frame_analysis(y)
    feats, contour = _summarize(fa)
    if _is_musical(feats):                   # the whole clip is music: use all of it
        return classify(feats), feats, contour

    fps = C.SR / C.HOP
    win, step = int(2.0 * fps), int(0.25 * fps)
    n = fa["n"]

    regions = []
    for lo in range(0, max(n - win, 0) + 1, step):
        wf, _ = _summarize(fa, lo, min(lo + win, n))
        # Stricter than the final rule: a window must be clearly musical to be picked
        # out of a mixed clip, so a stretch of talking can't pass as a "section".
        if (wf["active_s"] >= C.MIN_ACTIVE_S and wf["voiced_ratio"] >= C.SEGMENT_MIN_VOICED
                and wf["note_coverage"] >= C.SEGMENT_MIN_NOTES):
            if regions and lo <= regions[-1][1]:
                regions[-1][1] = min(lo + win, n)   # overlaps the previous one: extend it
            else:
                regions.append([lo, min(lo + win, n)])

    if regions:
        lo, hi = max(regions, key=lambda r: fa["held"][r[0]:r[1]].sum())
        held_idx = np.flatnonzero(fa["held"][lo:hi])
        if held_idx.size:                            # trim to the held notes (+0.25 s margin)
            pad = int(0.25 * fps)
            lo, hi = max(lo + held_idx[0] - pad, 0), min(lo + held_idx[-1] + 1 + pad, n)
        if (hi - lo) / fps >= C.MIN_SEGMENT_S:
            seg_feats, seg_contour = _summarize(fa, lo, hi)
            kind = classify(seg_feats)
            if kind in ("humming", "singing"):
                return kind, seg_feats, seg_contour

    return classify(feats), feats, contour


def classify(feats):
    """Multi-condition rule. Returns 'noise', 'speech', 'humming' or 'singing'."""
    if feats["active_s"] < C.MIN_ACTIVE_S:
        return "noise"
    musical = (feats["voiced_ratio"] >= C.MIN_VOICED_RATIO
               and feats["note_coverage"] >= C.MIN_NOTE_COVERAGE)
    if not musical:
        return "speech" if feats["voiced_ratio"] >= 0.2 else "noise"
    if feats["formant_ratio"] >= C.SING_FORMANT_RATIO or feats["burst_rate"] >= C.SING_BURST_RATE:
        return "singing"
    return "humming"
