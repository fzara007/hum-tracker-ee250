"""Song identification for humming/singing clips.

Two methods, tried in order:
  1. ACRCloud humming recognition API (cloud, needs keys in .env).
  2. Local melody matcher: compares the clip's pitch contour against reference
     melodies you enrolled with tools/enroll_song.py, using subsequence dynamic
     time warping (DTW). Contours are key-normalized (median subtracted) so you
     can hum in any key, and DTW handles humming faster or slower than the reference.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import base64
import io
import hashlib
import hmac
import json
import re
import time

import numpy as np
import librosa
import requests
import soundfile as sf

from . import config as C

UNKNOWN = {"song": "unknown", "artist": "unknown", "song_source": "none", "song_confidence": 0.0}
DOWNSAMPLE = 4   # 16 ms frames -> 64 ms, keeps DTW fast


# ---------------- ACRCloud ----------------
def acr_configured():
    return bool(C.ACR_HOST and C.ACR_ACCESS_KEY and C.ACR_ACCESS_SECRET)


def section_wav_bytes(y, feats, max_s=12.0):
    """WAV bytes of the analyzed (musical) section of clip y, at most max_s long.

    ACRCloud only listens to the first ~12 s of a sample, so for a clip that starts
    with background noise we send the part where the humming/singing actually is.
    """
    lo = int(feats.get("segment_start_s", 0) * C.SR)
    n = int(min(feats.get("segment_s", len(y) / C.SR), max_s) * C.SR)
    seg = y[lo:lo + n] if n > C.SR else y[:int(max_s * C.SR)]
    buf = io.BytesIO()
    sf.write(buf, seg.astype(np.float32), C.SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def acr_identify(sample):
    """Send audio (WAV bytes, or a path to a WAV file) to ACRCloud's identify endpoint.

    Returns a result dict (song, artist, song_source, song_confidence 0-1, acr_type)
    for the best match, or None for no match / errors. Scores below ACR_MIN_SCORE are
    treated as no match.
    """
    if not isinstance(sample, (bytes, bytearray)):
        with open(sample, "rb") as f:
            sample = f.read()
    ts = str(int(time.time()))
    # Signature: HMAC-SHA1 over these six lines, base64-encoded (ACRCloud protocol v1)
    to_sign = "\n".join(["POST", "/v1/identify", C.ACR_ACCESS_KEY, "audio", "1", ts])
    signature = base64.b64encode(
        hmac.new(C.ACR_ACCESS_SECRET.encode(), to_sign.encode(), hashlib.sha1).digest()
    ).decode()
    data = {
        "access_key": C.ACR_ACCESS_KEY,
        "sample_bytes": str(len(sample)),
        "timestamp": ts,
        "signature": signature,
        "data_type": "audio",
        "signature_version": "1",
    }
    try:
        r = requests.post(f"https://{C.ACR_HOST}/v1/identify",
                          files={"sample": ("clip.wav", bytes(sample), "audio/wav")},
                          data=data, timeout=20)
        result = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"[acr] request failed: {e}")
        return None

    status = result.get("status", {})
    if status.get("code") != 0:          # 1001 = no match; anything else is an error
        if status.get("code") != 1001:
            print(f"[acr] error {status.get('code')}: {status.get('msg')} "
                  "(check ACR_HOST / keys in .env, and that the trial is active)")
        return None

    meta = result.get("metadata", {})
    candidates = ([dict(m, _type="humming") for m in meta.get("humming", [])]
                  + [dict(m, _type="music") for m in meta.get("music", [])])
    if not candidates:
        return None

    def norm(m):   # music scores are 0-100, humming scores 0-1; normalize to 0-1
        sc = float(m.get("score", 0))
        return sc / 100.0 if sc > 1 else sc

    best = max(candidates, key=norm)
    conf = norm(best)
    if conf < C.ACR_MIN_SCORE:
        return None
    artists = ", ".join(a.get("name", "") for a in best.get("artists", [])) or "unknown"
    return {"song": best.get("title", "unknown"), "artist": artists,
            "song_source": "acrcloud", "song_confidence": round(conf, 3),
            "acr_type": best["_type"]}


# ---------------- Local melody library ----------------
def normalize_contour(contour):
    c = np.asarray(contour, dtype=float)[::DOWNSAMPLE]
    if len(c) == 0:
        return c
    return c - np.median(c)


def _song_key(title, artist):
    return f"{title} \u2014 {artist}".lower().strip()


_LIB_CACHE = {"mtime": None, "takes": []}


def load_library():
    """All saved takes as a list of (info, contour). Cached; reloads when index.json changes."""
    index_path = C.LIBRARY_DIR / "index.json"
    if not index_path.exists():
        return []
    mtime = index_path.stat().st_mtime
    if _LIB_CACHE["mtime"] != mtime:
        index = json.loads(index_path.read_text())
        takes = []
        for take_id, info in index.items():
            p = C.LIBRARY_DIR / f"{take_id}.npy"
            if p.exists():
                info = dict(info, take_id=take_id)
                info.setdefault("song_key", _song_key(info["title"], info.get("artist", "unknown")))
                takes.append((info, np.load(p)))
        _LIB_CACHE.update(mtime=mtime, takes=takes)
    return _LIB_CACHE["takes"]


def add_take(title, artist, contour, source):
    """Save one take (pitch contour only, ~1-2 KB) of a song to the library.

    Keeps at most LIB_MAX_TAKES_PER_SONG per song; the oldest takes are dropped.
    Returns the number of takes now stored for that song.
    """
    C.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    index_path = C.LIBRARY_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    key = _song_key(title, artist)
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "song"
    take_id = f"{base}-{int(time.time() * 1000)}"
    np.save(C.LIBRARY_DIR / f"{take_id}.npy", normalize_contour(contour))
    index[take_id] = {"title": title, "artist": artist, "song_key": key,
                      "source": source, "added": int(time.time())}

    same = sorted((t for t, i in index.items() if i.get("song_key", _song_key(i["title"], i.get("artist", "unknown"))) == key),
                  key=lambda t: index[t].get("added", 0))
    for old in same[:-C.LIB_MAX_TAKES_PER_SONG]:
        (C.LIBRARY_DIR / f"{old}.npy").unlink(missing_ok=True)
        del index[old]

    tmp = index_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=1))
    tmp.replace(index_path)                     # atomic: a reader never sees half a file
    return min(len(same), C.LIB_MAX_TAKES_PER_SONG)


def good_for_library(feats, contour):
    """Only save clean takes: mostly pitched and enough melody to be useful."""
    melody_s = len(contour) * C.HOP / C.SR
    return feats["voiced_ratio"] >= C.LIB_MIN_VOICED_RATIO and melody_s >= C.LIB_MIN_MELODY_S


def dtw_cost(query, reference, shifts=np.arange(-6, 6.5, 0.5)):
    """Average semitone error of the best alignment of `query` inside `reference`.

    Median-centering only fixes the key when both contours cover the same part of
    the song, so we also try transposing the query by -6..+6 semitones and keep
    the best result (handles humming just one phrase in a different key).
    """
    if len(query) < 5 or len(reference) < 5:
        return float("inf")
    if len(query) > len(reference):          # subsequence DTW needs query <= reference
        query, reference = reference, query
    best = float("inf")
    for s in shifts:
        cost = np.minimum(np.abs((query + s)[:, None] - reference[None, :]), 6.0)
        D, _ = librosa.sequence.dtw(C=cost, subseq=True)
        best = min(best, float(D[-1, :].min() / len(query)))
    return best


def song_costs(query, takes):
    """Best (lowest) DTW cost per song over its takes: {song_key: (cost, info)}."""
    best = {}
    for info, ref in takes:
        c = dtw_cost(query, ref)
        k = info["song_key"]
        if k not in best or c < best[k][0]:
            best[k] = (c, info)
    return best


def decide(costs):
    """Nearest-neighbour decision with a rejection rule.

    Accept the closest song only if (a) its melody error is below DTW_MAX_COST and
    (b) it beats the runner-up song by at least DTW_MIN_MARGIN. Otherwise "unknown",
    so humming a song that isn't in the library doesn't get forced onto one that is.
    Returns (info, cost, margin) or None.
    """
    if not costs:
        return None
    ranked = sorted(costs.values(), key=lambda t: t[0])
    best_cost, info = ranked[0]
    margin = ranked[1][0] - best_cost if len(ranked) > 1 else float("inf")
    if best_cost > C.DTW_MAX_COST or margin < C.DTW_MIN_MARGIN:
        return None
    return info, best_cost, margin


def match_local(contour):
    result = decide(song_costs(normalize_contour(contour), load_library()))
    if result is None:
        return None
    info, cost, margin = result
    return {"song": info["title"], "artist": info.get("artist", "unknown"),
            "song_source": "local", "song_confidence": round(max(0.0, 1 - cost / (2 * C.DTW_MAX_COST)), 3)}


def identify_song(wav_path, contour, sample=None):
    """Local melody library first (fast, knows your songs, any language), then ACRCloud."""
    res = match_local(contour)
    if res:
        return res
    if acr_configured():
        res = acr_identify(sample if sample is not None else wav_path)
        if res:
            res.pop("acr_type", None)
            return res
    return dict(UNKNOWN)
