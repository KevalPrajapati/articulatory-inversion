"""Dependency-free web app: record/upload audio -> animated midsagittal mouth.

Uses only the Python stdlib for HTTP (no Flask/FastAPI) plus the local `mouthgen`
package (SPARC inversion + pose mapping). Serves index.html and exposes:

    POST /generate   body = raw audio bytes (wav/webm/ogg/mp3...)
                     -> JSON { fr, n, duration, poses:[...] }

The SPARC model is loaded once at startup and reused. Run:

    source venv/bin/activate
    python -m webapp.server            # then open http://127.0.0.1:8000
"""
import json
import os
import sys
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote_plus

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mouthgen.inversion import invert, _get_model
from mouthgen.postprocess import ema_to_player_poses
from mouthgen.io_utils import EMA_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index.html")
HOST, PORT = "127.0.0.1", 8000


def audio_to_payload(audio_bytes, suffix=".bin", transcript=""):
    """Raw audio bytes -> player payload dict (poses + timing).

    If `transcript` is given, also run forced alignment for the karaoke caption
    and phoneme HUD. Alignment failure is non-fatal — the mouth still returns.
    """
    # librosa (via inversion) reads from a path; write the upload to a temp file.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        path = f.name
    try:
        ema, fps = invert(path)
        poses = ema_to_player_poses(ema, EMA_NAMES, round_to=3)
        n = len(poses)
        payload = {"fr": round(fps, 3), "n": n, "duration": round(n / fps, 3), "poses": poses}
        if transcript.strip():
            try:
                from mouthgen.align import align
                from mouthgen.canonical import canonical_poses
                al = align(path, transcript, fps)
                payload["sentence"] = transcript.strip()
                payload["words"] = al["words"]
                payload["phon"] = al["phon"]
                # canonical "target" articulation of the same words (phoneme-driven)
                payload["goal"] = canonical_poses(al["phon"], n)
            except Exception as e:
                traceback.print_exc()
                payload["align_error"] = str(e)
        return payload
    finally:
        os.unlink(path)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(INDEX, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/generate":
            return self._send(404, json.dumps({"error": "not found"}))
        try:
            length = int(self.headers.get("Content-Length", 0))
            audio = self.rfile.read(length)
            if not audio:
                return self._send(400, json.dumps({"error": "empty audio"}))
            suffix = "." + (self.headers.get("X-Audio-Ext", "webm").lstrip("."))
            qs = parse_qs(parsed.query)
            transcript = unquote_plus(qs.get("t", [""])[0])
            payload = audio_to_payload(audio, suffix=suffix, transcript=transcript)
            self._send(200, json.dumps(payload))
        except Exception as e:
            traceback.print_exc()
            self._send(500, json.dumps({"error": str(e)}))

    def log_message(self, fmt, *args):
        sys.stderr.write("  " + (fmt % args) + "\n")


def main():
    print("loading SPARC model (once)...", flush=True)
    _get_model()
    print(f"ready → open http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
