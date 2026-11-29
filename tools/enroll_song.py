"""Add a reference melody to the local song library (used when ACRCloud is off or
doesn't find a match). Record yourself humming the song's main melody for
10-20 seconds, then:

    python tools/enroll_song.py hum_reference.wav --title "Bohemian Rhapsody" --artist "Queen"

Enrolling 2-3 recordings of the same song (different takes) improves matching.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.processing import load_audio, extract_features  # noqa: E402
from server.song_id import normalize_contour  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--title", required=True)
    ap.add_argument("--artist", default="unknown")
    args = ap.parse_args()

    feats, contour = extract_features(load_audio(args.audio))
    if len(contour) < 50:
        sys.exit(f"Only {len(contour)} pitched frames found; record a longer/clearer hum.")

    C.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    index_path = C.LIBRARY_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    base = re.sub(r"[^a-z0-9]+", "-", args.title.lower()).strip("-") or "song"
    slug, n = base, 2
    while slug in index:            # allow several takes of the same song
        slug, n = f"{base}-{n}", n + 1
    np.save(C.LIBRARY_DIR / f"{slug}.npy", normalize_contour(contour))
    index[slug] = {"title": args.title, "artist": args.artist}
    index_path.write_text(json.dumps(index, indent=2))
    print(f"Enrolled '{args.title}' as {slug} ({len(contour)} pitched frames, "
          f"median pitch {feats['pitch_median_hz']} Hz)")


if __name__ == "__main__":
    main()
