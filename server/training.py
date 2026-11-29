"""Training for the humming/singing/speech/noise classifier, including continuous
(background) retraining from clips that Spotify or ACRCloud confirmed as music.

Two kinds of training data:
  * hand-labeled clips: data/train/<label>/*.wav, recorded with tools/collect.py.
    These are the ground truth and the ONLY data used to judge a model.
  * auto-labeled examples: data/auto_train.jsonl, one line per clip that Spotify
    (sing-along) or ACRCloud (song match) confirmed as music. Only the 35 feature
    numbers are stored (no audio). Humming vs. singing comes from the hand-tuned
    rules, which are good at that distinction; Spotify only confirms "music".

Safety check (the "gate"): with k-fold cross-validation on the hand-labeled clips,
compare a model trained on hand-labeled data only against one trained on
hand-labeled + auto data, both tested on the same held-out hand-labeled clips.
The auto data is only used if it doesn't lower that accuracy. This stops the
system from teaching itself its own mistakes.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import json
import threading
import time
import warnings

import numpy as np

from . import config as C
from .model import LABELS, feature_names, feature_vector
from .processing import analyze_clip, load_audio

warnings.filterwarnings("ignore")
_retrain_lock = threading.Lock()


# ---------------- auto-labeled examples ----------------
def save_auto_example(label, source, x):
    """Append one confirmed example (feature vector only) to data/auto_train.jsonl."""
    C.DATA_DIR.mkdir(exist_ok=True)
    line = {"ts": int(time.time()), "label": label, "source": source,
            "n_features": len(x), "x": [round(float(v), 6) for v in x]}
    with open(C.AUTO_TRAIN_FILE, "a") as f:
        f.write(json.dumps(line) + "\n")


def load_auto():
    if not C.AUTO_TRAIN_FILE.exists():
        return np.empty((0, len(feature_names()))), []
    X, y = [], []
    for line in C.AUTO_TRAIN_FILE.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("n_features") == len(feature_names()) and d.get("label") in LABELS:
            X.append(d["x"])
            y.append(d["label"])
    return np.array(X).reshape(-1, len(feature_names())), y


def count_auto():
    return len(load_auto()[1])


# ---------------- hand-labeled clips (features cached) ----------------
def load_labeled(progress=False):
    """Feature vectors for data/train/<label>/*.wav, plus the rules' answer for each.

    Features are cached in data/train_features.json (keyed by file + size) so a
    retrain only analyzes new clips.
    """
    cache_path = C.DATA_DIR / "train_features.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("_names") != feature_names():
        cache = {"_names": feature_names()}
    X, y, rules, files = [], [], [], []
    for label in LABELS:
        for wav in sorted((C.TRAIN_DIR / label).glob("*.wav")):
            key = f"{label}/{wav.name}:{wav.stat().st_size}"
            if key not in cache:
                audio = load_audio(wav)
                rule_kind, feats, _ = analyze_clip(audio)
                cache[key] = {"x": feature_vector(audio, feats).tolist(), "rule": rule_kind}
            X.append(cache[key]["x"])
            y.append(label)
            rules.append(cache[key]["rule"])
            files.append(wav.name)
            if progress:
                print(f"\r  features for {len(X)} hand-labeled clips", end="", flush=True)
    if progress:
        print()
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(cache_path)
    return np.array(X).reshape(-1, len(feature_names())), y, rules, files


# ---------------- training + gate ----------------
def _new_pipeline():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=0))


def _fit(X, y, weights):
    p = _new_pipeline()
    p.fit(X, y, randomforestclassifier__sample_weight=weights)
    return p


def train(use_auto=True, progress=False):
    """Train, run the gate, save the model if allowed. Returns a result dict."""
    import joblib
    from sklearn.model_selection import StratifiedKFold

    X, y, rules, files = load_labeled(progress)
    counts = {l: y.count(l) for l in LABELS if l in y}
    if len(counts) < 2 or min(counts.values()) < 3:
        raise ValueError(f"need >= 2 labels with >= 3 hand-labeled clips each; have {counts}")
    Xa, ya = load_auto() if use_auto else (np.empty((0, X.shape[1])), [])
    wa = np.full(len(ya), C.AUTO_SAMPLE_WEIGHT)

    folds = min(5, min(counts.values()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    pred_base, pred_auto = [None] * len(y), [None] * len(y)
    y_arr = np.array(y)
    for tr, te in cv.split(X, y):
        base = _fit(X[tr], y_arr[tr], np.ones(len(tr)))
        for i, p in zip(te, base.predict(X[te])):
            pred_base[i] = p
        if len(ya):
            Xt = np.vstack([X[tr], Xa])
            yt = np.concatenate([y_arr[tr], ya])
            both = _fit(Xt, yt, np.concatenate([np.ones(len(tr)), wa]))
            for i, p in zip(te, both.predict(X[te])):
                pred_auto[i] = p
    acc = lambda pred: float(np.mean([a == b for a, b in zip(y, pred)]))
    acc_base = acc(pred_base)
    acc_auto = acc(pred_auto) if len(ya) else None
    use_it = len(ya) > 0 and acc_auto >= acc_base
    final_pred = pred_auto if use_it else pred_base

    if use_it:
        model = _fit(np.vstack([X, Xa]), np.concatenate([y_arr, ya]), np.concatenate([np.ones(len(y)), wa]))
    else:
        model = _fit(X, y_arr, np.ones(len(y)))
    bundle = {"pipeline": model, "feature_names": feature_names(), "n_train": len(y),
              "n_auto": len(ya) if use_it else 0, "n_auto_seen": len(ya),
              "cv_accuracy": acc(final_pred), "counts": counts, "trained_at": time.time()}
    tmp = C.MODEL_PATH.with_suffix(".tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(C.MODEL_PATH)                        # atomic swap
    return {"bundle": bundle, "y": y, "pred": final_pred, "rules": rules, "files": files,
            "acc_base": acc_base, "acc_auto": acc_auto, "used_auto": use_it,
            "n_auto": len(ya), "folds": folds, "counts": counts, "model": model}


def maybe_retrain_in_background(current_model, on_new_model):
    """Start a background retrain once RETRAIN_EVERY new auto examples have arrived."""
    if not C.AUTO_TRAIN or current_model is None:
        return
    new = count_auto() - current_model.n_auto_seen
    if new < C.RETRAIN_EVERY or _retrain_lock.locked():
        return

    def job():
        with _retrain_lock:
            print(f"[retrain] {new} new confirmed clips -> retraining in the background...")
            try:
                r = train(use_auto=True)
            except Exception as e:
                print(f"[retrain] failed: {e}")
                return
            if r["used_auto"]:
                print(f"[retrain] accepted: accuracy on your hand-labeled clips "
                      f"{r['acc_base']:.1%} without vs {r['acc_auto']:.1%} with {r['n_auto']} confirmed clips")
            else:
                print(f"[retrain] confirmed clips not used: they'd lower accuracy on your hand-labeled "
                      f"clips ({r['acc_base']:.1%} -> {r['acc_auto']:.1%}); kept hand-labeled-only model")
            on_new_model()

    threading.Thread(target=job, daemon=True).start()
