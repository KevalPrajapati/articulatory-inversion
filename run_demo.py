"""Run the SPARC acoustic-to-articulatory inversion demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from invert import DEFAULT_DEVICE, DEFAULT_MODEL, DEFAULT_SAMPLE_RATE, invert, load_audio
from visualize import animate_midsagittal, plot_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio wav -> predicted EMA trajectories + visualizations.")
    parser.add_argument("wav_path", help="Path to a mono or stereo wav file.")
    parser.add_argument("--out-dir", default="outputs", help="Directory for .npy, .png, and animation outputs.")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=["en", "multi", "en+", "feature_extraction"])
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device, e.g. cpu, cuda, cuda:0, or mps.")
    parser.add_argument("--animation-format", default="gif", choices=["gif", "mp4"])
    args = parser.parse_args()

    wav_path = Path(args.wav_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = wav_path.stem

    wav = load_audio(wav_path, target_sr=DEFAULT_SAMPLE_RATE)
    ema = invert(wav, DEFAULT_SAMPLE_RATE, model_name=args.model, device=args.device)

    ema_path = out_dir / f"{stem}_ema.npy"
    png_path = out_dir / f"{stem}_trajectories.png"
    anim_path = out_dir / f"{stem}_midsagittal.{args.animation_format}"

    np.save(ema_path, ema)
    plot_trajectories(ema, png_path)
    animate_midsagittal(ema, wav_path, anim_path)

    duration = len(wav) / DEFAULT_SAMPLE_RATE
    print(f"audio: {wav_path}")
    print(f"model: {args.model}")
    print(f"device: {args.device}")
    print(f"duration_s: {duration:.2f}")
    print(f"ema_shape: {tuple(ema.shape)}")
    print(f"ema_npy: {ema_path}")
    print(f"trajectory_png: {png_path}")
    print(f"midsagittal_animation: {anim_path}")


if __name__ == "__main__":
    main()

