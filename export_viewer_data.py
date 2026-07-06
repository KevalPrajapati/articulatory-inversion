"""Convert a saved EMA .npy file into viewer/ema_data.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Export [T, 12] EMA .npy data as viewer JSON.")
    parser.add_argument("--input", default="outputs/tea_ema.npy", help="Input EMA .npy path.")
    parser.add_argument("--output", default="viewer/ema_data.json", help="Output JSON path.")
    args = parser.parse_args()

    ema = np.load(args.input)
    if ema.ndim != 2 or ema.shape[1] != 12:
        raise ValueError(f"Expected EMA shape [T, 12], got {ema.shape}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ema.astype(float).tolist()), encoding="utf-8")
    print(f"Wrote {out_path} from {args.input} with shape {ema.shape}")


if __name__ == "__main__":
    main()
