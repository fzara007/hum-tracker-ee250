"""TCP audio receiver.

Each ESP32 clip is one TCP connection:
    "HUM1 <device_id> <sample_rate>\n" + raw int16 little-endian mono PCM until close.
The receiver saves the clip as a WAV file and puts it on a queue for processing,
so a slow API call never blocks the next upload.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import socketserver
import time
import wave

from . import config as C


class ClipHandler(socketserver.StreamRequestHandler):
    timeout = 5   # seconds without data before we give up on a connection

    def handle(self):
        peer = self.client_address[0]
        try:
            header = self.rfile.readline(128).decode("ascii", "replace").split()
        except OSError:
            return
        if len(header) != 3 or header[0] != "HUM1":
            print(f"[recv] bad header from {peer}: {header}")
            return
        device, rate = header[1], int(header[2])
        started = time.time()
        max_bytes = C.MAX_CLIP_SECONDS * rate * 2
        audio = bytearray()
        try:
            while len(audio) < max_bytes:
                chunk = self.rfile.read1(4096) if hasattr(self.rfile, "read1") else self.rfile.read(4096)
                if not chunk:
                    break
                audio.extend(chunk)
        except OSError:   # timeout or reset: keep what we got
            pass
        if len(audio) % 2:
            audio = audio[:-1]
        seconds = len(audio) / (2 * rate)
        if seconds < 0.5:
            print(f"[recv] ignoring {seconds:.2f}s clip from {device}")
            return

        C.CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        path = C.CLIPS_DIR / f"{device}_{int(started * 1000)}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(bytes(audio))
        print(f"[recv] {seconds:.1f}s clip from {device} ({peer}) -> {path.name}")
        self.server.clip_queue.put({"path": path, "device": device,
                                    "start_ts": started, "seconds": seconds})


class ClipServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, clip_queue):
        self.clip_queue = clip_queue
        super().__init__((C.AUDIO_HOST, C.AUDIO_PORT), ClipHandler)
