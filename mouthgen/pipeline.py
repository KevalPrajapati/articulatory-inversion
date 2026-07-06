"""End-to-end: audio file -> talking midsagittal-mouth GIF.

Chains the three stages (inversion -> postprocess -> render). Each stage is also
usable on its own via `python -m mouthgen.<stage>`; this just wires them together
in-process (no intermediate files unless you ask with --save-intermediates).

    python -m mouthgen.pipeline audio.wav out.gif
    python -m mouthgen.pipeline audio.wav out.gif --caption "hello world"
    python -m mouthgen.pipeline audio.wav out.gif --save-intermediates
"""
import os

from .inversion import invert
from .postprocess import ema_to_poses
from .render import render
from .io_utils import EMA_NAMES, save_ema, save_poses


def generate(audio_path, out_gif, caption="", smooth=True, k=None, sigma=None,
             save_intermediates=False):
    from . import postprocess as pp
    kw = {}
    if k is not None:
        kw["k"] = k
    if sigma is not None:
        kw["sigma"] = sigma

    ema, fps = invert(audio_path, smooth=smooth)
    poses = ema_to_poses(ema, EMA_NAMES, **kw)

    if save_intermediates:
        base = os.path.splitext(out_gif)[0]
        save_ema(base + "_ema.npz", ema, fps)
        save_poses(base + "_poses.npz", poses, fps, caption=caption)

    render(poses, fps, out_gif, caption=caption)
    return out_gif, len(poses), fps


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="audio -> talking-mouth GIF")
    ap.add_argument("audio")
    ap.add_argument("out", help="output .gif")
    ap.add_argument("--caption", default="", help="subtitle text under the HUD")
    ap.add_argument("--no-smooth", action="store_true", help="skip savgol on EMA")
    ap.add_argument("-k", type=float, default=None, help="gain scale (default 3.0)")
    ap.add_argument("--sigma", type=float, default=None, help="temporal smoothing (default 1.1)")
    ap.add_argument("--save-intermediates", action="store_true",
                    help="also write <out>_ema.npz and <out>_poses.npz")
    a = ap.parse_args()
    out, n, fps = generate(a.audio, a.out, caption=a.caption, smooth=not a.no_smooth,
                           k=a.k, sigma=a.sigma, save_intermediates=a.save_intermediates)
    print(f"wrote {out}  ({n} frames @ {fps:.2f} Hz)")


if __name__ == "__main__":
    _cli()
