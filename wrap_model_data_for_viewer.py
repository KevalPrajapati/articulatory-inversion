"""Wrap a model-predicted EMA .npy into the viewer JSON.

The 12 channels written here are NOT raw SPARC EMA: they are anatomically
anchored, y-up *layout* coordinates (anchor + per-articulator-scaled
displacement, lightly Savitzky-Golay smoothed) produced by
``visualize.ema_to_layout``. The browser player's ``pointFromFrame`` applies the
final pixel scale and the y-up -> screen-down sign flip (``X0 + v*SX``,
``Y0 - v*SY``), so anatomy (upper lip above lower lip above jaw) is preserved.
invert() itself is left untouched so validate.py stays honest.
"""

import json
from pathlib import Path

import numpy as np

from visualize import ema_to_layout


def main():
    ema = np.load("outputs/education_ema.npy")

    # (T, 6, 2) anatomically-anchored, y-up -> flatten back to the 12-channel
    # order the viewer indexes (TD_x, TD_y, TB_x, ... LL_x, LL_y).
    layout = ema_to_layout(ema)
    frames = layout.reshape(len(layout), 12).astype(float).tolist()

    target = {
        "version": 1,
        "word": "education (actual model prediction)",
        "ipa": "",
        "accent": "Generated TTS",
        "frameRate": 50.0,
        "duration": len(frames) / 50.0,
        "channels": [
            "tongue_dorsum_x", "tongue_dorsum_y",
            "tongue_body_x", "tongue_body_y",
            "tongue_tip_x", "tongue_tip_y",
            "lower_incisor_x", "lower_incisor_y",
            "upper_lip_x", "upper_lip_y",
            "lower_lip_x", "lower_lip_y",
        ],
        "frames": frames,
        "segments": [
            {
                "id": "full",
                "label": "prediction",
                "start": 0.0,
                "end": len(frames) / 50.0,
                "caption": "Raw, realistic model prediction derived from TTS audio.",
            }
        ],
        "phonemeTicks": [],
        "notes": "Model output mapped to anatomically anchored layout coords (schematic, not mm).",
    }

    out_path = Path("viewer/model_prediction_target.json")
    out_path.write_text(json.dumps(target, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} with {len(frames)} frames")


if __name__ == "__main__":
    main()
