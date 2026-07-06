"""Generate browser-facing SPARC demo data by REUSING the validated pipeline.

This script does NOT reimplement inversion or the layout transform. It imports
and calls the exact same functions the research repo's viewer/animation use:

    from invert import invert, load_audio          # acoustic -> [T, 12] EMA
    from visualize import ema_to_layout             # EMA -> (T, 6, 2) anchored coords

For each clip it writes, into sparc-web-demo/data/<clip>/:
    ema.npy      raw [T, 12] float32 EMA @ 50 Hz  (straight from invert())
    layout.json  ema_to_layout() coords + backdrop geometry + metadata
    audio.wav    the source wav (16 kHz mono) for browser playback

Run from the repo root with the project venv active:
    python sparc-web-demo/generate_data.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

# --- Reuse the real, validated pipeline. Same functions, no reimplementation. --
from invert import (
    DEFAULT_SAMPLE_RATE,
    EMA_ARTICULATORS,
    EMA_CHANNELS,
    invert,
    load_audio,
)
from visualize import (
    ANATOMICAL_ANCHORS,
    _ALVEOLAR_RIDGE,
    _BACKDROP_CURVES,
    _HEAD_BACK,
    _HEAD_CHIN,
    _HEAD_FRONT,
    _LOWER_LIP_REST,
    _RIDGE_TARGET,
    _UPPER_LIP_REST,
    ema_to_layout,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = DEMO_ROOT / "data"
FRAME_RATE = 50.0

# Clips to generate: (folder name, source wav, display word, optional segments).
# Segments are coarse, human-labelled phoneme spans purely for the caption strip;
# they are flagged approximate in metadata and never affect the geometry.
CLIPS = [
    {
        "name": "tea",
        "wav": REPO_ROOT / "samples" / "tea.wav",
        "word": "tea",
        "ipa": "/tiː/",
        "segments": [
            {"label": "t", "ipa": "t", "start": 0.00, "end": 0.16},
            {"label": "ea", "ipa": "iː", "start": 0.16, "end": 1.29},
        ],
    },
    {
        "name": "education",
        "wav": REPO_ROOT / "samples" / "education.wav",
        "word": "education",
        "ipa": "/ˌɛdʒuˈkeɪʃən/",
        "segments": None,
    },
    {
        "name": "perfect_education",
        "wav": REPO_ROOT / "samples" / "perfect_education.wav",
        "word": "education",
        "ipa": "/ˌɛdʒuˈkeɪʃən/",
        "segments": None,
    },
]


def _curve_list(pts):
    """Control points -> [[x, y], ...] plain lists for JSON."""
    return [[float(x), float(y)] for x, y in pts]


def backdrop_payload() -> dict:
    """Export the SAME backdrop control points visualize.py draws, y-up layout."""
    return {
        "anchors": [[float(x), float(y)] for x, y in ANATOMICAL_ANCHORS],
        "curves": {k: _curve_list(v) for k, v in _BACKDROP_CURVES.items()},
        "alveolarRidge": _curve_list(_ALVEOLAR_RIDGE),
        "ridgeTarget": [float(_RIDGE_TARGET[0]), float(_RIDGE_TARGET[1])],
        "head": {
            "front": _curve_list(_HEAD_FRONT),
            "chin": _curve_list(_HEAD_CHIN),
            "back": _curve_list(_HEAD_BACK),
        },
        "lipRest": {
            "upper": {"center": list(_UPPER_LIP_REST[0]),
                      "width": _UPPER_LIP_REST[1], "height": _UPPER_LIP_REST[2]},
            "lower": {"center": list(_LOWER_LIP_REST[0]),
                      "width": _LOWER_LIP_REST[1], "height": _LOWER_LIP_REST[2]},
        },
    }


def process_clip(clip: dict) -> dict:
    name = clip["name"]
    wav_path = clip["wav"]
    out_dir = DATA_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Real pipeline: load audio and invert to [T, 12] EMA @ 50 Hz.
    wav = load_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
    ema = invert(wav, DEFAULT_SAMPLE_RATE)              # <-- reused invert()
    ema = np.asarray(ema, dtype=np.float32)
    np.save(out_dir / "ema.npy", ema)

    # 2) Real transform: EMA -> anatomically-anchored (T, 6, 2) y-up layout.
    layout = ema_to_layout(ema)                         # <-- reused ema_to_layout()
    layout = np.asarray(layout, dtype=np.float64)

    # 3) Copy source wav for browser playback.
    shutil.copyfile(wav_path, out_dir / "audio.wav")

    duration = len(wav) / DEFAULT_SAMPLE_RATE
    payload = {
        "word": clip["word"],
        "ipa": clip.get("ipa"),
        "frameRate": FRAME_RATE,
        "numFrames": int(layout.shape[0]),
        "durationSec": float(duration),
        "articulators": EMA_ARTICULATORS,
        "channels": EMA_CHANNELS,
        # (T, 6, 2) y-up layout coords: articulator order matches `articulators`.
        # articulator index -> 0 tongue_dorsum, 1 tongue_body, 2 tongue_tip,
        # 3 lower_incisor(jaw), 4 upper_lip, 5 lower_lip.
        "layout": layout.round(5).tolist(),
        "backdrop": backdrop_payload(),
        "segments": clip.get("segments"),
        "segmentsApproximate": clip.get("segments") is not None,
        "audio": "audio.wav",
        "source": "reused invert() + ema_to_layout() from the research repo",
    }
    with open(out_dir / "layout.json", "w") as f:
        json.dump(payload, f)

    return {
        "name": name,
        "emaShape": tuple(ema.shape),
        "frames": int(layout.shape[0]),
        "duration": round(duration, 3),
        "dir": str(out_dir),
    }


def main() -> None:
    results = []
    for clip in CLIPS:
        if not clip["wav"].exists():
            print(f"SKIP {clip['name']}: {clip['wav']} not found")
            continue
        results.append(process_clip(clip))

    print("\n=== generated ===")
    for r in results:
        print(f"{r['name']:20s} ema{r['emaShape']}  {r['frames']} frames  "
              f"{r['duration']}s  -> {r['dir']}")


if __name__ == "__main__":
    main()
