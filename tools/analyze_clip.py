"""Print the features, classification and song match for audio files, without the
server or MQTT. Use this to tune the thresholds in server/config.py: record a few
clips of humming, singing and talking, run them through here, and pick thresholds
that separate them. (Good material for the write-up's "iteration" story.)

    python tools/analyze_clip.py hum1.wav sing1.wav talk1.wav

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.processing import load_audio, analyze_clip  # noqa: E402
from server.song_id import match_local  # noqa: E402

cols = ["segment_start_s", "segment_s", "active_s", "voiced_ratio", "note_coverage", "formant_ratio", "hf_ratio", "burst_rate", "pitch_median_hz"]
print(f"{'file':28s} {'kind':8s} " + " ".join(f"{c:>15s}" for c in cols) + "  local_match")
for path in sys.argv[1:]:
    kind, feats, contour = analyze_clip(load_audio(path))
    m = match_local(contour) if kind in ("humming", "singing") else None
    match = f"{m['song']} ({m['song_confidence']})" if m else "-"
    print(f"{Path(path).name[:28]:28s} {kind:8s} " + " ".join(f"{feats[c]:>15}" for c in cols) + f"  {match}")
