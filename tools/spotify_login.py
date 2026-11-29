"""One-time Spotify login for sing-along detection.

Setup (once):
  1. Go to https://developer.spotify.com/dashboard, log in, "Create app".
     - Redirect URI: http://127.0.0.1:8888/callback   (Spotify no longer allows "localhost")
     - API: Web API
  2. Put the app's Client ID and Client Secret in .env:
       SPOTIFY_CLIENT_ID=...
       SPOTIFY_CLIENT_SECRET=...
  3. In the VM, run:  python tools/spotify_login.py
     A browser opens; log in and click "Agree". The token is saved to
     data/.spotify_token (keep it private; the server refreshes it automatically).

Run it again any time to check the connection: it prints what's playing now.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.spotify_link import make_auth, spotify_configured  # noqa: E402


def main():
    if not spotify_configured():
        sys.exit("Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in .env first (see the top of this file).")
    import spotipy
    C.DATA_DIR.mkdir(exist_ok=True)
    auth = make_auth(open_browser=True)
    print(f"Logging in (redirect URI {C.SPOTIFY_REDIRECT_URI}). If no browser opens, open the URL\n"
          "printed below, log in, and paste the address you end up on back here.")
    sp = spotipy.Spotify(auth_manager=auth)
    auth.get_access_token(as_dict=False)          # triggers the browser login if needed
    print(f"Logged in. Token saved to {C.SPOTIFY_TOKEN_FILE}.")

    pb = sp.current_playback()
    if pb and pb.get("is_playing") and pb.get("item"):
        item = pb["item"]
        print(f"Now playing: {item['name']} - {', '.join(a['name'] for a in item['artists'])}")
    else:
        print("Nothing playing right now.")
    recent = sp.current_user_recently_played(limit=3).get("items", [])
    for r in recent:
        t = r["track"]
        print(f"Recently played: {t['name']} - {', '.join(a['name'] for a in t['artists'])} ({r['played_at']})")


if __name__ == "__main__":
    main()
