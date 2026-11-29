"""Collect labeled training clips for the ML classifier.

Tell the server what you're about to do; every clip it receives is then saved under
data/train/<label>/ until you change the label or stop. The server doesn't need a
restart.

    python tools/collect.py humming      # now hum ~15 times (short and long, soft and loud)
    python tools/collect.py singing      # then sing ~15 times
    python tools/collect.py speech       # talk normally ~15 times
    python tools/collect.py noise        # silence, typing, door, roommates in the background
    python tools/collect.py stop         # stop saving
    python tools/collect.py status       # how many clips per label

You can also add existing recordings (e.g. ones you already know the label of):
    python tools/collect.py add humming data/clips/esp32-room_1795928858428.wav ...

Aim for at least 15 clips per label, recorded in the places/conditions you'll demo in.
Then run: python tools/train_model.py

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.model import LABELS  # noqa: E402


def status():
    current = C.COLLECT_LABEL_FILE.read_text().strip() if C.COLLECT_LABEL_FILE.exists() else None
    print(f"Collecting: {current or 'off'}")
    for label in LABELS:
        n = len(list((C.TRAIN_DIR / label).glob("*.wav")))
        print(f"  {label:8s} {n:3d} clips {'(need >= 15)' if n < 15 else ''}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    cmd = sys.argv[1]
    C.DATA_DIR.mkdir(exist_ok=True)
    if cmd == "stop":
        C.COLLECT_LABEL_FILE.unlink(missing_ok=True)
        print("Stopped collecting.")
    elif cmd == "status":
        pass
    elif cmd == "add":
        label, files = sys.argv[2], sys.argv[3:]
        if label not in LABELS:
            sys.exit(f"label must be one of {LABELS}")
        dest = C.TRAIN_DIR / label
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / Path(f).name)
        print(f"Added {len(files)} clip(s) as '{label}'.")
    elif cmd in LABELS:
        C.COLLECT_LABEL_FILE.write_text(cmd)
        print(f"Collecting: every new clip is saved as '{cmd}'.")
    else:
        sys.exit(f"Unknown command '{cmd}'. Use one of {LABELS}, stop, status, add.")
    status()


if __name__ == "__main__":
    main()
