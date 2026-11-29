"""Small trained classifier (random forest) for humming / singing / speech / noise.

Train it with tools/train_model.py on clips you recorded with tools/collect.py.
If data/model.joblib exists (and USE_MODEL is true), the server uses the model;
otherwise it falls back to the hand-tuned rules in processing.classify().

Features per clip (or per musical section, when processing.analyze_clip found one):
  * the hand-designed measurements: pitched share, held-note coverage, formant
    (1-3 kHz) share, 3-8 kHz share, consonant bursts, median pitch, active share
  * MFCCs 1-13 (mean and standard deviation): a compact description of timbre,
    i.e. what the sound "sounds like" independent of loudness (MFCC 0 is skipped)
  * spectral flatness (noise-like vs. tonal) and spectral centroid (brightness)

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import numpy as np
import librosa

from . import config as C
from .processing import highpass

LABELS = ["humming", "singing", "speech", "noise"]
HAND_FEATURES = ["voiced_ratio", "note_coverage", "formant_ratio", "hf_ratio",
                 "burst_rate", "pitch_median_hz"]


def feature_names():
    names = list(HAND_FEATURES) + ["active_share", "flatness_mean", "centroid_mean"]
    names += [f"mfcc{i}_mean" for i in range(1, 14)] + [f"mfcc{i}_std" for i in range(1, 14)]
    return names


def feature_vector(y, feats):
    """Fixed-length feature vector for the analyzed section of clip y."""
    lo = int(feats["segment_start_s"] * C.SR)
    hi = lo + int(feats["segment_s"] * C.SR)
    seg = highpass(y[lo:hi] if hi - lo > C.FRAME * 4 else y)

    mfcc = librosa.feature.mfcc(y=seg, sr=C.SR, n_mfcc=14, n_fft=C.FRAME, hop_length=C.HOP)[1:]
    flat = librosa.feature.spectral_flatness(y=seg, n_fft=C.FRAME, hop_length=C.HOP)[0]
    cent = librosa.feature.spectral_centroid(y=seg, sr=C.SR, n_fft=C.FRAME, hop_length=C.HOP)[0]

    vec = [float(feats[k]) for k in HAND_FEATURES]
    vec += [feats["active_s"] / max(feats["segment_s"], 1e-6),
            float(np.mean(flat)), float(np.mean(cent))]
    vec += list(mfcc.mean(axis=1)) + list(mfcc.std(axis=1))
    return np.array(vec, dtype=float)


class TrainedClassifier:
    """Wraps the saved scikit-learn pipeline. load() returns None if there's no model."""

    def __init__(self, bundle):
        self.pipeline = bundle["pipeline"]
        self.n_train = bundle.get("n_train", 0)
        self.n_auto = bundle.get("n_auto", 0)            # confirmed clips used in training
        self.n_auto_seen = bundle.get("n_auto_seen", 0)  # confirmed clips existing at last retrain
        self.cv_accuracy = bundle.get("cv_accuracy")
        if bundle.get("feature_names") != feature_names():
            raise ValueError("model was trained with different features; retrain it")

    @classmethod
    def load(cls):
        if not C.USE_MODEL or not C.MODEL_PATH.exists():
            return None
        import joblib
        return cls(joblib.load(C.MODEL_PATH))

    def predict(self, y, feats):
        """Return (label, confidence 0-1)."""
        x = feature_vector(y, feats).reshape(1, -1)
        proba = self.pipeline.predict_proba(x)[0]
        i = int(np.argmax(proba))
        return str(self.pipeline.classes_[i]), float(proba[i])
