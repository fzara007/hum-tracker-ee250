"""Train and evaluate the humming/singing/speech/noise classifier.

Reads the labeled clips in data/train/<label>/*.wav (collected with tools/collect.py),
extracts features (server/model.py), and:
  1. evaluates a random forest with stratified k-fold cross-validation, i.e. every
     clip is predicted by a model that never saw it during training,
  2. evaluates the hand-tuned rules on the same clips for comparison,
  3. prints accuracy, a confusion matrix and the most important features,
  4. trains on all clips and saves data/model.joblib (the server loads it on start),
  5. writes the same report to data/model_report.txt (handy for the write-up).

    python tools/train_model.py

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.model import LABELS, feature_names, feature_vector  # noqa: E402
from server.processing import analyze_clip, load_audio  # noqa: E402

warnings.filterwarnings("ignore")


def confusion(y_true, y_pred, labels):
    width = max(len(l) for l in labels) + 2
    lines = [" " * width + "predicted ->", " " * width + "".join(f"{l[:7]:>9}" for l in labels)]
    for t in labels:
        row = [sum(1 for a, b in zip(y_true, y_pred) if a == t and b == p) for p in labels]
        lines.append(f"{t:<{width}}" + "".join(f"{n:9d}" for n in row))
    return "\n".join(lines)


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    X, y, rules, files = [], [], [], []
    for label in LABELS:
        for wav in sorted((C.TRAIN_DIR / label).glob("*.wav")):
            audio = load_audio(wav)
            rule_kind, feats, _ = analyze_clip(audio)
            X.append(feature_vector(audio, feats))
            y.append(label)
            rules.append(rule_kind)
            files.append(wav.name)
            print(f"\r  extracted features from {len(X)} clips", end="", flush=True)
    print()
    present = [l for l in LABELS if l in y]
    counts = {l: y.count(l) for l in present}
    if len(present) < 2 or min(counts.values()) < 3:
        sys.exit(f"Need at least 2 labels with >= 3 clips each; have {counts}. Collect more with tools/collect.py.")
    X = np.array(X)

    pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=0))
    folds = min(5, min(counts.values()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    pred = list(cross_val_predict(pipeline, X, y, cv=cv))

    acc = np.mean([a == b for a, b in zip(y, pred)])
    rule_acc = np.mean([a == b for a, b in zip(y, rules)])
    music = lambda k: k in ("humming", "singing")
    music_acc = np.mean([music(a) == music(b) for a, b in zip(y, pred)])
    rule_music_acc = np.mean([music(a) == music(b) for a, b in zip(y, rules)])

    pipeline.fit(X, y)
    importances = pipeline[-1].feature_importances_
    top = sorted(zip(feature_names(), importances), key=lambda t: -t[1])[:8]

    report = [
        f"Trained {time.strftime('%Y-%m-%d %H:%M')} on {len(y)} clips: {counts}",
        "",
        f"{folds}-fold cross-validated accuracy (each clip predicted by a model that didn't train on it):",
        f"  random forest:     {acc:6.1%}   (music vs. not-music: {music_acc:.1%})",
        f"  hand-tuned rules:  {rule_acc:6.1%}   (music vs. not-music: {rule_music_acc:.1%})",
        "",
        "Random forest confusion matrix (rows = what you actually did):",
        confusion(y, pred, present),
        "",
        "Hand-tuned rules confusion matrix:",
        confusion(y, rules, present),
        "",
        "Most important features:",
        *[f"  {name:16s} {imp:.3f}" for name, imp in top],
        "",
        "Misclassified by the forest (file: actual -> predicted):",
        *[f"  {f}: {a} -> {b}" for f, a, b in zip(files, y, pred) if a != b],
    ]
    text = "\n".join(report)
    print(text)

    joblib.dump({"pipeline": pipeline, "feature_names": feature_names(), "n_train": len(y),
                 "cv_accuracy": float(acc), "counts": counts}, C.MODEL_PATH)
    (C.DATA_DIR / "model_report.txt").write_text(text + "\n")
    print(f"\nSaved {C.MODEL_PATH} and data/model_report.txt. Restart the server to use the model.")


if __name__ == "__main__":
    main()
