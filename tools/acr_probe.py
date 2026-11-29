"""Send labeled clips to ACRCloud once and see what scores it gives each label.

Use this to choose ACR_TIEBREAK_MIN_SCORE: the score a match needs before the server
lets ACRCloud overrule the ML model ("this is music after all"). A good threshold is
above every score ACRCloud gives your speech/noise clips but below most of the scores
it gives your humming/singing.

    python tools/acr_probe.py                    # up to 10 clips per label
    python tools/acr_probe.py --per-label 20
    python tools/acr_probe.py --labels singing speech

Each clip costs one API request (the free trial counts them), and the musical section
is sent, max 12 s, the same way the server does it. Results are also saved to
data/acr_probe.csv.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.model import LABELS  # noqa: E402
from server.processing import analyze_clip, load_audio  # noqa: E402
from server.song_id import acr_configured, acr_identify, section_wav_bytes  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=10)
    ap.add_argument("--labels", nargs="*", default=LABELS)
    args = ap.parse_args()
    if not acr_configured():
        sys.exit("Set ACR_HOST, ACR_ACCESS_KEY and ACR_ACCESS_SECRET in .env first.")
    C.ACR_MIN_SCORE = 0.0          # report every match, however weak

    rows = []
    for label in args.labels:
        clips = sorted((C.TRAIN_DIR / label).glob("*.wav"))[: args.per_label]
        for wav in clips:
            y = load_audio(wav)
            _, feats, _ = analyze_clip(y)
            res = acr_identify(section_wav_bytes(y, feats))
            score = res["song_confidence"] if res else 0.0
            title = f"{res['song']} - {res['artist']} ({res['acr_type']})" if res else "no match"
            print(f"{label:8s} {wav.name}  score {score:.2f}  {title}")
            rows.append({"label": label, "file": wav.name, "score": score,
                         "match": title, "section_s": feats["segment_s"]})
            time.sleep(1.0)        # stay well under the request rate limit

    with open(C.DATA_DIR / "acr_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nScores per label (0 = no match):")
    for label in args.labels:
        sc = sorted((r["score"] for r in rows if r["label"] == label), reverse=True)
        if sc:
            matched = sum(1 for s in sc if s > 0)
            print(f"  {label:8s} matched {matched}/{len(sc)}  scores: {', '.join(f'{s:.2f}' for s in sc)}")
    non_music = [r["score"] for r in rows if r["label"] in ("speech", "noise")]
    if non_music:
        top = max(non_music)
        print(f"\nHighest score on speech/noise: {top:.2f}. "
              f"Set ACR_TIEBREAK_MIN_SCORE a bit above it (e.g. {min(top + 0.05, 1):.2f}) in .env.")


if __name__ == "__main__":
    main()
