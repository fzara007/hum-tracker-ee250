"""Hum-tracker server: receive clips -> process -> identify -> publish.

Run from the project root:
    python -m server.main

Publishes to MQTT:
  hum/events    one message per clip (kind, song, features)
  hum/sessions  one message per singing/humming session (clips close together in time)

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import json
import shutil
import sys
import queue
import threading
import time

from . import config as C
from .processing import load_audio, analyze_clip
from .model import TrainedClassifier, feature_vector
from .training import save_auto_example, maybe_retrain_in_background
from .spotify_link import SpotifyLink
from .publisher import Publisher
from .receiver import ClipServer
from .song_id import (identify_song, UNKNOWN, acr_configured, acr_identify, section_wav_bytes,
                      add_take, good_for_library)

MUSICAL = ("humming", "singing")
MODEL = None   # TrainedClassifier, loaded in main()
SPOTIFY = None  # SpotifyLink, loaded in main()


class SessionTracker:
    """Groups musical clips into sessions separated by > SESSION_GAP_S of silence."""

    def __init__(self, publisher):
        self.pub = publisher
        self.lock = threading.Lock()
        self.current = None

    def add(self, event, end_ts):
        with self.lock:
            s = self.current
            if s and event["ts"] / 1000 - s["end"] > C.SESSION_GAP_S:
                self._close()
                s = None
            if s is None:
                s = self.current = {"device": event["device"], "start": event["ts"] / 1000,
                                    "end": end_ts, "clips": 0, "sung_s": 0.0, "songs": set()}
            s["end"] = max(s["end"], end_ts)
            s["clips"] += 1
            s["sung_s"] += event["active_s"]   # time with actual sound, not silence padding
            if event["song"] != "unknown":
                s["songs"].add(event["song"])

    def check_idle(self):
        with self.lock:
            if self.current and time.time() - self.current["end"] > C.SESSION_GAP_S:
                self._close()

    def _close(self):
        s = self.current
        self.current = None
        msg = {"ts": int(s["start"] * 1000), "device": s["device"],
               "duration_s": round(s["end"] - s["start"], 1),
               "sung_s": round(s["sung_s"], 1), "clips": s["clips"],
               "distinct_songs": len(s["songs"])}
        self.pub.publish(C.TOPIC_SESSIONS, msg)
        print(f"[session] closed: {msg}")


def reload_model():
    """Swap in the freshly trained model (called from the background retrain thread)."""
    global MODEL
    try:
        MODEL = TrainedClassifier.load()
        print(f"[retrain] server now using model trained on {MODEL.n_train} hand-labeled"
              f" + {MODEL.n_auto} confirmed clips")
    except Exception as e:
        print(f"[retrain] reload failed, keeping previous model: {e}")


def process_clip(item, pub, sessions):
    path = item["path"]
    t0 = time.time()
    y = load_audio(path)
    rule_kind, feats, contour = analyze_clip(y)
    kind, classifier, confidence = rule_kind, "rules", 1.0
    model_kind = None
    if MODEL is not None:
        kind, confidence = MODEL.predict(y, feats)
        classifier, model_kind = "model", kind
        # Split the job: the model decides music vs. not-music (where it's strongest);
        # if both agree it's music, the rules decide humming vs. singing, because their
        # 1-3 kHz formant measure holds up better in noise than the model's learned sense.
        if C.HUM_SING_FROM_RULES and kind in MUSICAL and rule_kind in MUSICAL:
            kind = rule_kind
    song = dict(UNKNOWN)
    # "Disputed": the model says speech/noise but the hand-tuned rules say humming/singing.
    disputed = kind not in MUSICAL and rule_kind in MUSICAL

    # Sing-along: was Spotify playing something while this clip was recorded?
    playing = None
    if SPOTIFY and (kind in MUSICAL or disputed):
        playing = SPOTIFY.song_during(item["start_ts"], item["start_ts"] + item["seconds"])

    if disputed and playing:
        # Tie-breaker 1 (Spotify): rules hear music AND a song was playing -> you were
        # singing along; music from the speaker often makes the model think "speech".
        kind, classifier = rule_kind, "spotify"
    elif disputed and C.ACR_TIEBREAK and acr_configured():
        # Tie-breaker 2 (ACRCloud): a confident song match promotes the clip to music.
        res = acr_identify(section_wav_bytes(y, feats))
        if res and res["song_confidence"] >= C.ACR_TIEBREAK_MIN_SCORE:
            res.pop("acr_type", None)
            kind, classifier, song = rule_kind, "api", res
        else:
            print(f"[acr] tie-breaker: no confident match "
                  f"({res['song_confidence'] if res else 'none'}), keeping '{kind}'")

    if kind in MUSICAL and song["song"] == "unknown":
        # Song ID order: Spotify sing-along -> local melody library -> ACRCloud
        song = playing or identify_song(path, contour, section_wav_bytes(y, feats))
        # Self-filling library: a Spotify sing-along tells us which song this melody
        # is, so save it. Later, with Spotify idle, the local matcher can recognize it.
        if playing and C.LIB_AUTO_ENROLL and good_for_library(feats, contour):
            n = add_take(playing["song"], playing["artist"], contour, source="spotify")
            print(f"[library] saved take {n}/{C.LIB_MAX_TAKES_PER_SONG} of '{playing['song']}'")

    # Continuous learning: clips confirmed as music by an outside source (Spotify
    # sing-along or an ACRCloud match) become extra training examples (features only).
    # Humming vs. singing comes from the rules (Spotify can't tell them apart).
    if C.AUTO_TRAIN and kind in MUSICAL and song["song_source"] in ("spotify", "acrcloud"):
        label = rule_kind if rule_kind in MUSICAL else kind
        save_auto_example(label, song["song_source"], feature_vector(y, feats))
        maybe_retrain_in_background(MODEL, reload_model)

    event = {"ts": int(item["start_ts"] * 1000), "device": item["device"], "kind": kind,
             "classifier": classifier, "kind_confidence": round(confidence, 3),
             "rule_kind": rule_kind, "model_kind": model_kind or "none", **song, **feats}
    pub.publish(C.TOPIC_EVENTS, event)
    with open(C.EVENTS_LOG, "a") as f:
        f.write(json.dumps(event) + "\n")
    if kind in MUSICAL:
        sessions.add(event, item["start_ts"] + item["seconds"])

    part = (f" [music at {feats['segment_start_s']}-{feats['segment_start_s'] + feats['segment_s']:.1f}s of {feats['duration_s']}s]"
            if feats["segment_s"] < feats["duration_s"] - 0.5 else "")
    via = {"model": (f" (model: music {confidence:.0%}; rules: {rule_kind})"
                     if model_kind in MUSICAL and rule_kind in MUSICAL and C.HUM_SING_FROM_RULES
                     else f" (model {confidence:.0%}, rules said {rule_kind})"),
           "api": f" (model said speech/noise; rules said {rule_kind}; ACRCloud match settled it)",
           "spotify": f" (model said speech/noise; rules said {rule_kind}; Spotify was playing, so sing-along)",
           }.get(classifier, "")
    print(f"[proc] {path.name}: {kind:8s}{via}{part} song={song['song']!r} ({song['song_source']}) "
          f"voiced={feats['voiced_ratio']} notes={feats['note_coverage']} "
          f"formant={feats['formant_ratio']} hf={feats['hf_ratio']} bursts/s={feats['burst_rate']} [{time.time() - t0:.1f}s]")

    # Training-data collection: while data/collect_label.txt exists, save every clip
    # under that label (tools/collect.py manages the file).
    label = C.COLLECT_LABEL_FILE.read_text().strip() if C.COLLECT_LABEL_FILE.exists() else ""
    if label:
        dest = C.TRAIN_DIR / label
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest / path.name)
        print(f"[collect] saved as '{label}' ({len(list(dest.glob('*.wav')))} clips in this class)")

    # Privacy: never keep speech/noise audio; keep musical clips only if KEEP_AUDIO=true
    if not (C.KEEP_AUDIO and kind in MUSICAL):
        path.unlink(missing_ok=True)


def worker(q, pub, sessions):
    while True:
        try:
            item = q.get(timeout=10)
        except queue.Empty:
            sessions.check_idle()
            continue
        try:
            process_clip(item, pub, sessions)
        except Exception as e:   # one bad clip must not kill the server
            print(f"[proc] error on {item['path']}: {e!r}")
        sessions.check_idle()


def main():
    # Print each log line immediately, even when output is piped (e.g. `| tee server.log`).
    sys.stdout.reconfigure(line_buffering=True)
    C.DATA_DIR.mkdir(exist_ok=True)
    C.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    pub = Publisher()
    sessions = SessionTracker(pub)
    q = queue.Queue()
    threading.Thread(target=worker, args=(q, pub, sessions), daemon=True).start()

    server = ClipServer(q)
    print(f".env: {C.ENV_STATUS}")
    print(f"Thresholds: MIN_VOICED_RATIO={C.MIN_VOICED_RATIO} MIN_NOTE_COVERAGE={C.MIN_NOTE_COVERAGE} "
          f"SING_FORMANT_RATIO={C.SING_FORMANT_RATIO} SING_BURST_RATE={C.SING_BURST_RATE} KEEP_AUDIO={C.KEEP_AUDIO}")
    global MODEL, SPOTIFY
    try:
        SPOTIFY = SpotifyLink.load()
    except Exception as e:
        print(f"Spotify not used: {e}")
    print("Spotify sing-along: on" if SPOTIFY else "Spotify sing-along: off")
    try:
        MODEL = TrainedClassifier.load()
    except Exception as e:   # e.g. trained with an older feature set
        print(f"Model not used: {e}")
    print(f"Classifier: trained model ({MODEL.n_train} hand-labeled + {MODEL.n_auto} confirmed clips, "
          f"CV accuracy {MODEL.cv_accuracy:.0%}; retrains every {C.RETRAIN_EVERY} new confirmed clips)" if MODEL
          else "Classifier: hand-tuned rules (no model; train one with tools/train_model.py)")
    print(f"Clips are saved to {C.CLIPS_DIR}" if C.KEEP_AUDIO else "Clips are deleted after processing (KEEP_AUDIO=false)")
    print(f"Listening for ESP32 audio on {C.AUDIO_HOST}:{C.AUDIO_PORT}; "
          f"MQTT -> {C.MQTT_HOST}:{C.MQTT_PORT}; ACRCloud {'on' if acr_configured() else 'off'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down")
    finally:
        server.server_close()
        pub.close()


if __name__ == "__main__":
    main()
