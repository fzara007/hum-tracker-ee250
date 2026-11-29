"""Central settings for the hum-tracker server.

Every value can be overridden with an environment variable or a line in the
project's .env file (see .env.example). Thresholds live here so they can be
tuned with tools/analyze_clip.py without touching the processing code.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = ROOT / ".env"
try:
    from dotenv import load_dotenv
    ENV_STATUS = "loaded" if load_dotenv(ENV_FILE) else f"not found at {ENV_FILE} (using defaults)"
except ImportError:
    ENV_STATUS = "IGNORED: python-dotenv is not installed (pip install python-dotenv)"


def _env(name, default):
    return os.environ.get(name, default)


def _float(name, default):
    return float(_env(name, default))


def _bool(name, default):
    return str(_env(name, default)).lower() in ("1", "true", "yes", "on")


# ---- Network ----
AUDIO_HOST = _env("AUDIO_HOST", "0.0.0.0")      # listen on all interfaces so the ESP32 can reach us
AUDIO_PORT = int(_env("AUDIO_PORT", 5005))
MQTT_HOST = _env("MQTT_HOST", "localhost")
MQTT_PORT = int(_env("MQTT_PORT", 1883))
TOPIC_EVENTS = "hum/events"
TOPIC_SESSIONS = "hum/sessions"

# ---- ACRCloud humming recognition (optional) ----
ACR_HOST = _env("ACR_HOST", "")                  # e.g. identify-us-west-2.acrcloud.com
ACR_ACCESS_KEY = _env("ACR_ACCESS_KEY", "")
ACR_ACCESS_SECRET = _env("ACR_ACCESS_SECRET", "")
ACR_MIN_SCORE = _float("ACR_MIN_SCORE", 0.0)     # ignore matches below this score
# ---- Spotify sing-along detection (optional; tools/spotify_login.py) ----
SPOTIFY_CLIENT_ID = _env("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = _env("SPOTIFY_CLIENT_SECRET", "")
SPOTIFY_REDIRECT_URI = _env("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback")

ACR_TIEBREAK = _bool("ACR_TIEBREAK", True)       # model says not-music but rules say music -> ask ACRCloud
ACR_TIEBREAK_MIN_SCORE = _float("ACR_TIEBREAK_MIN_SCORE", 0.75)  # match score needed to overrule the model
                                                  # (pick it with tools/acr_probe.py)

# ---- Storage ----
DATA_DIR = ROOT / "data"
CLIPS_DIR = DATA_DIR / "clips"
LIBRARY_DIR = DATA_DIR / "library"               # local reference melodies (tools/enroll_song.py)
EVENTS_LOG = DATA_DIR / "events.jsonl"           # local backup copy of every event
KEEP_AUDIO = _bool("KEEP_AUDIO", False)          # privacy: delete clips after processing unless true
TRAIN_DIR = DATA_DIR / "train"                   # labeled clips for the ML model (tools/collect.py)
COLLECT_LABEL_FILE = DATA_DIR / "collect_label.txt"  # while this exists, every clip is saved under that label
SPOTIFY_TOKEN_FILE = DATA_DIR / ".spotify_token"     # private: Spotify login token
MODEL_PATH = DATA_DIR / "model.joblib"           # written by tools/train_model.py
USE_MODEL = _bool("USE_MODEL", True)             # use the trained model if it exists (else the rules)
HUM_SING_FROM_RULES = _bool("HUM_SING_FROM_RULES", True)  # model: music or not; rules: humming vs singing
AUTO_TRAIN = _bool("AUTO_TRAIN", True)           # learn from clips Spotify/ACRCloud confirmed as music
AUTO_TRAIN_FILE = DATA_DIR / "auto_train.jsonl"  # their feature vectors (no audio)
RETRAIN_EVERY = int(_env("RETRAIN_EVERY", 25))   # retrain in the background after this many new ones
AUTO_SAMPLE_WEIGHT = _float("AUTO_SAMPLE_WEIGHT", 0.5)  # auto labels count half as much as hand labels
MAX_CLIP_SECONDS = 30

# ---- Signal processing ----
SR = 16000
HOP = 256            # 16 ms analysis hop
FRAME = 1024         # 64 ms analysis window
FMIN_HZ = 65         # lowest pitch tracked (~C2)
FMAX_HZ = 1000       # highest pitch tracked

# ---- Classification thresholds (tune these with tools/analyze_clip.py) ----
MIN_ACTIVE_S = _float("MIN_ACTIVE_S", 1.0)            # less active sound than this -> "noise"
MIN_VOICED_RATIO = _float("MIN_VOICED_RATIO", 0.70)   # share of active frames with a clear pitch
MIN_NOTE_COVERAGE = _float("MIN_NOTE_COVERAGE", 0.20) # share of voiced time spent on held notes
MIN_SEGMENT_S = _float("MIN_SEGMENT_S", 2.0)          # shortest musical section kept from a mixed clip
SEGMENT_MIN_VOICED = _float("SEGMENT_MIN_VOICED", 0.80)  # a 2 s window must be this pitched ...
SEGMENT_MIN_NOTES = _float("SEGMENT_MIN_NOTES", 0.30)    # ... and this note-like to count as a musical section
HELD_NOTE_MIN_FRAMES = int(_env("HELD_NOTE_MIN_FRAMES", 12))  # 12 x 16 ms = ~190 ms; speech syllables glide/are shorter
SING_FORMANT_RATIO = _float("SING_FORMANT_RATIO", 0.005)  # 1-3 kHz share in pitched frames; singing > humming
SING_HF_RATIO = _float("SING_HF_RATIO", 0.01)         # (logged only; superseded by SING_FORMANT_RATIO)
SING_BURST_RATE = _float("SING_BURST_RATE", 0.8)      # consonant bursts per second; lyrics have them

# ---- Local melody matching ----
DTW_MAX_COST = _float("DTW_MAX_COST", 0.7)            # average semitone error allowed for a match
DTW_MIN_MARGIN = _float("DTW_MIN_MARGIN", 0.15)        # best song must beat the runner-up by this much

# ---- Self-filling song library (sing-alongs identified by Spotify) ----
LIB_AUTO_ENROLL = _bool("LIB_AUTO_ENROLL", True)       # save the melody of every Spotify sing-along
LIB_MAX_TAKES_PER_SONG = int(_env("LIB_MAX_TAKES_PER_SONG", 8))
LIB_MIN_VOICED_RATIO = _float("LIB_MIN_VOICED_RATIO", 0.80)  # only clean, mostly-pitched takes ...
LIB_MIN_MELODY_S = _float("LIB_MIN_MELODY_S", 3.0)           # ... with at least this much melody

# ---- Sessions ----
SESSION_GAP_S = _float("SESSION_GAP_S", 120)          # silence longer than this ends a session
