"""Stage 3 — pose params -> animated GIF.

Draws each pose frame with the midsagittal artwork (art.draw) and adds an
optional sentence subtitle + time cursor, then writes a GIF.

Run standalone:
    python -m mouthgen.render poses.npz out.gif
    python -m mouthgen.render poses.npz out.gif --caption "hello world"
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from . import art
from .io_utils import POSE_PARAMS, load_poses


def render(poses, fps, out_path, caption="", gif_fps=50, dpi=80):
    """poses: (T,7) array in POSE_PARAMS order -> GIF at out_path."""
    N = len(poses)
    fig, ax = plt.subplots(figsize=(6, 7)); fig.set_facecolor(art.BG)

    def frame(i):
        art.draw(ax, dict(zip(POSE_PARAMS, poses[i])))
        ax.set_ylim(4, 128)                       # headroom for caption/HUD
        if caption:
            ax.text(55, 124, caption, ha="center", va="center", color=art.INK,
                    fontsize=8.5, family="DejaVu Sans")
        frac = i / (N - 1) if N > 1 else 0.0
        ax.plot([18, 92], [118, 118], color="#d8cbb8", lw=3, solid_capstyle="round", zorder=20)
        ax.plot([18, 18 + frac * 74], [118, 118], color=art.TONGUE_E, lw=3,
                solid_capstyle="round", zorder=21)
        ax.text(92, 113, f"{i / fps:0.2f}s", ha="right", va="center", color=art.INK, fontsize=8)

    anim = FuncAnimation(fig, frame, frames=range(N), interval=1000 / fps)
    anim.save(out_path, writer=PillowWriter(fps=gif_fps), dpi=dpi)
    plt.close(fig)
    return out_path


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="pose params -> GIF")
    ap.add_argument("poses", help="input poses .npz from stage 2")
    ap.add_argument("out", help="output .gif")
    ap.add_argument("--caption", default=None, help="override caption (default: from npz)")
    ap.add_argument("--gif-fps", type=int, default=50)
    a = ap.parse_args()
    poses, _, fps, cap = load_poses(a.poses)
    caption = a.caption if a.caption is not None else cap
    render(poses, fps, a.out, caption=caption, gif_fps=a.gif_fps)
    print(f"wrote {a.out}  ({len(poses)} frames @ {fps:.2f} Hz)")


if __name__ == "__main__":
    _cli()
