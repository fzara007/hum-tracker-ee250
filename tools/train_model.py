"""Train and evaluate the humming/singing/speech/noise classifier.

Reads the labeled clips in data/train/<label>/*.wav (collected with tools/collect.py)
plus the clips Spotify/ACRCloud confirmed as music (data/auto_train.jsonl, collected
automatically by the server), and (see server/training.py):
  1. evaluates a random forest with stratified k-fold cross-validation on the
     hand-labeled clips, with and without the confirmed clips, and only uses the
     confirmed clips if they don't lower that accuracy,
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
from server.model import LABELS, feature_names  # noqa: E402
from server.training import train  # noqa: E402

warnings.filterwarnings("ignore")


def confusion(y_true, y_pred, labels):
    width = max(len(l) for l in labels) + 2
    lines = [" " * width + "predicted ->", " " * width + "".join(f"{l[:7]:>9}" for l in labels)]
    for t in labels:
        row = [sum(1 for a, b in zip(y_true, y_pred) if a == t and b == p) for p in labels]
        lines.append(f"{t:<{width}}" + "".join(f"{n:9d}" for n in row))
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-auto", action="store_true", help="ignore the Spotify/ACRCloud-confirmed clips")
    args = ap.parse_args()

    try:
        r = train(use_auto=not args.no_auto, progress=True)
    except ValueError as e:
        sys.exit(f"{e}. Collect more with tools/collect.py.")
    y, pred, rules, files = r["y"], r["pred"], r["rules"], r["files"]
    present = [l for l in LABELS if l in y]
    music = lambda k: k in ("humming", "singing")
    acc = np.mean([a == b for a, b in zip(y, pred)])
    rule_acc = np.mean([a == b for a, b in zip(y, rules)])
    music_acc = np.mean([music(a) == music(b) for a, b in zip(y, pred)])
    rule_music_acc = np.mean([music(a) == music(b) for a, b in zip(y, rules)])
    top = sorted(zip(feature_names(), r["model"][-1].feature_importances_), key=lambda t: -t[1])[:8]

    if r["n_auto"] == 0:
        auto_line = "Confirmed (Spotify/ACRCloud) clips: none yet"
    elif r["used_auto"]:
        auto_line = (f"Confirmed clips: {r['n_auto']} USED (accuracy on hand-labeled clips "
                     f"{r['acc_base']:.1%} without -> {r['acc_auto']:.1%} with them)")
    else:
        auto_line = (f"Confirmed clips: {r['n_auto']} NOT used (they'd lower accuracy on hand-labeled "
                     f"clips: {r['acc_base']:.1%} -> {r['acc_auto']:.1%})")
    report = [
        f"Trained {time.strftime('%Y-%m-%d %H:%M')} on {len(y)} hand-labeled clips: {r['counts']}",
        auto_line,
        "",
        f"{r['folds']}-fold cross-validated accuracy on the hand-labeled clips (each clip predicted by a",
        "model that didn't train on it):",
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
    (C.DATA_DIR / "model_report.txt").write_text(text + "\n")
    print(f"\nSaved {C.MODEL_PATH} and data/model_report.txt. Restart the server to use the model.")


if __name__ == "__main__":
    main()
