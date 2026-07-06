"""Stage 2 — EMA -> pose parameters (the gain + smoothing that makes it read as speech).

Applies the per-channel gain vector (K * REL) that fixes the "everything flailing"
bug — big amplitude for tongue tip/jaw, near-still upper lip — plus Gaussian
temporal smoothing, then maps EMA deviations-from-rest onto perfect-mouth pose
params (jaw, tipx, tipy, dors, body, blade, gap).

Run standalone:
    python -m mouthgen.postprocess ema.npz poses.npz
    python -m mouthgen.postprocess ema.csv  poses.npz --fps 49.7
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .io_utils import POSE_PARAMS, load_ema, load_ema_csv, save_poses

# ---- tuning (defaults carried over from perfect_generation.py) -------------
K = 3.0                       # global gain scale
REL = {"TD_x": 0.65, "TD_y": 0.55, "TB_x": 0.85, "TB_y": 0.80,
       "TT_x": 1.00, "TT_y": 1.10, "LI_x": 0.28, "LI_y": 0.82,
       "UL_x": 0.15, "UL_y": 0.22, "LL_x": 0.28, "LL_y": 0.73}
SMOOTH_SIGMA = 1.1
REST_UL_y, REST_LL_y = 2.0, -4.0      # rest lip aperture = 6


def ema_to_poses(ema, names, k=K, rel=REL, sigma=SMOOTH_SIGMA):
    """(T,12) EMA -> (T,7) pose array in POSE_PARAMS order."""
    ema = np.asarray(ema, float)
    col = {n: i for i, n in enumerate(names)}
    D = gaussian_filter1d(ema, sigma=sigma, axis=0, mode="nearest")

    def dev(ch, i):
        return D[i, col[ch]] * k * rel[ch]

    clip = lambda v, lo, hi: float(np.clip(v, lo, hi))
    poses = np.empty((len(D), len(POSE_PARAMS)), float)
    for i in range(len(D)):
        dors = 49 + dev("TD_y", i)
        body = 47 + dev("TB_y", i)
        tipy = 49 + dev("TT_y", i)
        blade = 47 + 0.5 * (dev("TB_y", i) + dev("TT_y", i))
        tipx = 71 + dev("TT_x", i)
        jaw = 0.30 - dev("LI_y", i) * 0.06
        ap = (REST_UL_y + dev("UL_y", i)) - (REST_LL_y + dev("LL_y", i))
        gap = max(0.0, ap)
        poses[i] = [clip(jaw, 0.02, 1.0), clip(tipx, 62, 74), clip(tipy, 40, 58),
                    clip(dors, 40, 64), clip(body, 40, 58), clip(blade, 40, 58),
                    clip(gap, 0, 14)]
    return poses


def pose_row_to_dict(row):
    return dict(zip(POSE_PARAMS, row))


# ---- extended "player" poses (independent upper/lower lip) -----------------
# The HTML player (build_player.py / generation_player.html) uses a richer lip
# model than the GIF: independent upper vs lower lip offsets (ul/ll _dx,_dy) so
# labiodentals (/f,v/) read differently from bilabials. Same gain+smoothing.
LIP_V = 1.3   # lip vertical emphasis

PLAYER_PARAMS = ["jaw", "tipx", "tipy", "dors", "body", "blade",
                 "ul_dy", "ll_dy", "ul_dx", "ll_dx"]


def ema_to_player_poses(ema, names, k=K, rel=REL, sigma=SMOOTH_SIGMA, round_to=None):
    """(T,12) EMA -> list of extended pose dicts for the HTML canvas player.

    Port of build_player.pose(): independent lip offsets on top of the shared
    tongue/jaw mapping. `round_to` (e.g. 2/3) trims float precision for compact JSON.
    """
    ema = np.asarray(ema, float)
    col = {n: i for i, n in enumerate(names)}
    D = gaussian_filter1d(ema, sigma=sigma, axis=0, mode="nearest")

    def dev(ch, i):
        return D[i, col[ch]] * k * rel[ch]

    def clip(v, lo, hi, nd):
        v = float(np.clip(v, lo, hi))
        return round(v, nd) if round_to is not None else v

    poses = []
    for i in range(len(D)):
        dors = 49 + dev("TD_y", i); body = 47 + dev("TB_y", i)
        tipy = 49 + dev("TT_y", i); blade = 47 + 0.5 * (dev("TB_y", i) + dev("TT_y", i))
        tipx = 71 + dev("TT_x", i); jaw = 0.30 - dev("LI_y", i) * 0.06
        ul_dy = dev("UL_y", i) * LIP_V; ll_dy = dev("LL_y", i) * LIP_V
        ul_dx = dev("UL_x", i); ll_dx = dev("LL_x", i)
        nd3, nd2 = (3, 2) if round_to is None else (round_to, round_to)
        poses.append(dict(
            jaw=clip(jaw, 0.02, 1.0, nd3), tipx=clip(tipx, 62, 74, nd2),
            tipy=clip(tipy, 40, 58, nd2), dors=clip(dors, 40, 64, nd2),
            body=clip(body, 40, 58, nd2), blade=clip(blade, 40, 58, nd2),
            ul_dy=clip(ul_dy, -4, 5, nd2), ll_dy=clip(ll_dy, -6, 6, nd2),
            ul_dx=clip(ul_dx, -2, 2, nd2), ll_dx=clip(ll_dx, -3, 3, nd2)))
    return poses


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="EMA -> pose params")
    ap.add_argument("ema", help="input .npz or .csv from stage 1")
    ap.add_argument("out", help="output poses .npz")
    ap.add_argument("--fps", type=float, default=None, help="required if EMA is a .csv")
    ap.add_argument("--caption", default="")
    ap.add_argument("-k", type=float, default=K)
    ap.add_argument("--sigma", type=float, default=SMOOTH_SIGMA)
    a = ap.parse_args()

    if a.ema.lower().endswith(".csv"):
        ema, names = load_ema_csv(a.ema)
        if a.fps is None:
            ap.error("--fps is required when the EMA input is a .csv")
        fps = a.fps
    else:
        ema, names, fps = load_ema(a.ema)

    poses = ema_to_poses(ema, names, k=a.k, sigma=a.sigma)
    save_poses(a.out, poses, fps, caption=a.caption)
    print(f"wrote {a.out}  ({len(poses)} frames @ {fps:.2f} Hz)")


if __name__ == "__main__":
    _cli()
