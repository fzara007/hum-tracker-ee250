"""Spotify sing-along detection.

When you hum or sing while Spotify is playing, you're almost always singing along to
that song. So for every humming/singing clip the server asks Spotify (Web API) what
was playing during the clip. If something was, the clip is labeled with that track
(song_source = "spotify"), in any language, with no audio recognition needed.

Endpoints used (still available to Development Mode apps after the Feb 2026 changes):
  GET /me/player                  playback state: is_playing, item, progress_ms
  GET /me/player/recently-played  tracks played recently, with played_at timestamps

One-time login: python tools/spotify_login.py (stores a refreshable token in
data/.spotify_token; keep that file private).

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import time
from datetime import datetime, timezone

from . import config as C

SCOPES = "user-read-playback-state user-read-currently-playing user-read-recently-played"


def spotify_configured():
    return bool(C.SPOTIFY_CLIENT_ID and C.SPOTIFY_CLIENT_SECRET)


def make_auth(open_browser=False):
    from spotipy.cache_handler import CacheFileHandler
    from spotipy.oauth2 import SpotifyOAuth
    return SpotifyOAuth(client_id=C.SPOTIFY_CLIENT_ID, client_secret=C.SPOTIFY_CLIENT_SECRET,
                        redirect_uri=C.SPOTIFY_REDIRECT_URI, scope=SCOPES,
                        cache_handler=CacheFileHandler(cache_path=str(C.SPOTIFY_TOKEN_FILE)),
                        open_browser=open_browser)


def _track_info(item):
    artists = ", ".join(a.get("name", "") for a in item.get("artists", [])) or "unknown"
    return {"song": item.get("name", "unknown"), "artist": artists,
            "song_source": "spotify", "song_confidence": 1.0}


class SpotifyLink:
    def __init__(self, client):
        self.sp = client

    @classmethod
    def load(cls):
        """Return a SpotifyLink, or None if Spotify isn't set up / not logged in."""
        if not spotify_configured():
            return None
        if not C.SPOTIFY_TOKEN_FILE.exists():
            print("Spotify: not logged in yet (run python tools/spotify_login.py)")
            return None
        import spotipy
        return cls(spotipy.Spotify(auth_manager=make_auth(), requests_timeout=5, retries=1))

    def song_during(self, clip_start, clip_end):
        """The track that was playing while the clip was recorded (dict), or None.

        1. Current playback: if a track is playing now and it already started before
           the clip ended, it was playing during the clip.
        2. Otherwise recently played: a track whose play interval overlaps the clip
           (played_at is treated as when the track finished, so it started
           duration_ms before that).
        """
        now = time.time()
        try:
            pb = self.sp.current_playback()
            if pb and pb.get("is_playing") and pb.get("item") and pb["item"].get("type") == "track":
                started = now - pb.get("progress_ms", 0) / 1000.0
                if started <= clip_end:
                    return _track_info(pb["item"])

            recent = self.sp.current_user_recently_played(limit=10)
            for entry in recent.get("items", []):
                track = entry.get("track") or {}
                played_at = datetime.fromisoformat(entry["played_at"].replace("Z", "+00:00"))
                end = played_at.replace(tzinfo=played_at.tzinfo or timezone.utc).timestamp()
                start = end - track.get("duration_ms", 0) / 1000.0
                if start - 5 <= clip_end and clip_start <= end + 5:
                    return _track_info(track)
        except Exception as e:      # network hiccup, expired login, rate limit...
            print(f"[spotify] lookup failed: {e}")
        return None
