"""Serve the local Three.js EMA mouth viewer.

Browsers block fetch() for sibling files opened via file://, so the viewer must
be loaded over http://127.0.0.1.
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve viewer/index.html on localhost.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    viewer_dir = Path(__file__).resolve().parent / "viewer"
    handler = partial(SimpleHTTPRequestHandler, directory=str(viewer_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {viewer_dir}")
    print(f"Open {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer server.")


if __name__ == "__main__":
    main()
