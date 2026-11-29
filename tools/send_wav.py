"""Pretend to be the ESP32: stream an audio file to the server using the same protocol.

Lets you test the whole pipeline (server -> MQTT -> Telegraf -> InfluxDB -> Grafana)
before the microphones arrive, using recordings from your phone.

    python tools/send_wav.py my_humming.m4a --device phone-test
    python tools/send_wav.py clip.wav --host 192.168.1.50 --realtime

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np
import librosa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help="WAV/MP3/M4A file (anything librosa/ffmpeg can read)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=C.AUDIO_PORT)
    ap.add_argument("--device", default="sim")
    ap.add_argument("--realtime", action="store_true", help="send at real-time speed like the ESP32")
    args = ap.parse_args()

    y, _ = librosa.load(args.audio, sr=C.SR, mono=True)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()

    with socket.create_connection((args.host, args.port)) as s:
        s.sendall(f"HUM1 {args.device} {C.SR}\n".encode())
        chunk = 1024   # same as one ESP32 frame (512 samples)
        for i in range(0, len(pcm), chunk):
            s.sendall(pcm[i:i + chunk])
            if args.realtime:
                time.sleep(512 / C.SR)
    print(f"sent {len(y) / C.SR:.1f}s of audio to {args.host}:{args.port}")


if __name__ == "__main__":
    main()
