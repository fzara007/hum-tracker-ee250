"""Add a reference melody to the local song library (used when ACRCloud is off or
doesn't find a match). Record yourself humming the song's main melody for
10-20 seconds, then:

    python tools/enroll_song.py hum_reference.wav --title "Bohemian Rhapsody" --artist "Queen"

Enrolling 2-3 takes of the same song improves matching. Sing-alongs that Spotify
identifies are added automatically (server/main.py), so this is only needed for
songs you don't play on Spotify.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.processing import load_audio, extract_features  # noqa: E402
from server.song_id import add_take  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--title", required=True)
    ap.add_argument("--artist", default="unknown")
    args = ap.parse_args()

    feats, contour = extract_features(load_audio(args.audio))
    if len(contour) < 50:
        sys.exit(f"Only {len(contour)} pitched frames found; record a longer/clearer hum.")
    n = add_take(args.title, args.artist, contour, source="manual")
    print(f"Enrolled '{args.title}' ({len(contour)} pitched frames, median pitch "
          f"{feats['pitch_median_hz']} Hz). {n} take(s) of this song in the library.")


if __name__ == "__main__":
    main()
