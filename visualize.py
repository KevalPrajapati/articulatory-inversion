"""Visualization helpers for acoustic-to-articulatory inversion outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.signal import savgol_filter

from invert import EMA_ARTICULATORS, EMA_CHANNELS


# ---------------------------------------------------------------------------
# Anatomically-anchored screen mapping (visualization only).
#
# SPARC's EMA code is per-channel normalized with *independent* offsets, so its
# absolute values carry no cross-articulator geometry -- plotting the raw (x, y)
# pairs in one shared plane is what put the lips below the jaw. Instead we treat
# each channel as a DISPLACEMENT: subtract its own mean, rescale so every
# articulator moves a comparable amount, and add it to a hand-picked anatomical
# anchor. This is a readable schematic, not a millimeter reconstruction; the raw
# invert() output is left untouched so validate.py stays honest.
# ---------------------------------------------------------------------------

# Mid-sagittal anchors in a y-UP convention: +x is anterior (toward the lips),
# +y is superior (up). Order matches EMA_ARTICULATORS: tongue dorsum, tongue
# body, tongue tip, lower incisor (jaw), upper lip, lower lip. Picked so the
# tongue sits back-to-front (dorsum -> body -> tip), the jaw is low, and the
# upper lip is above the lower lip which is above the jaw.
ANATOMICAL_ANCHORS = np.array(
    [
        [-2.6, 0.15],   # tongue_dorsum : back of tongue, mid height
        [-1.3, 0.00],   # tongue_body   : mid tongue
        [0.4, -0.20],   # tongue_tip    : forward, just behind the teeth
        [1.3, -1.60],   # lower_incisor : forward and LOW (jaw)
        [2.3, 1.20],    # upper_lip     : most forward, HIGH
        [2.3, -0.35],   # lower_lip     : most forward, below upper lip / above jaw
    ],
    dtype=np.float64,
)

# Target on-screen motion amplitude (in anchor/layout units) per unit RMS of a
# channel's displacement. Keeps tongue swings (std ~1.3) from dwarfing the lips
# (std ~0.6) while staying smaller than the inter-anchor spacing (~1.3).
ARTICULATOR_AMP = 0.45

# The per-articulator gain (1 / its own RMS motion) is clamped to this multiple
# of the mean gain. Full equalization tames the tongue but would blow a nearly
# static articulator's small wiggle up to full scale and jump an anchor gap
# (e.g. upper lip crossing below lower lip). Clamping bounds that.
GAIN_CLAMP = (0.6, 1.8)


def ema_to_layout(
    ema: np.ndarray,
    amp: float = ARTICULATOR_AMP,
    smooth: bool = True,
) -> np.ndarray:
    """Map raw [T, 12] SPARC EMA to anatomically-anchored (T, 6, 2) points.

    Returns y-UP layout coordinates (anchor + per-articulator-scaled
    displacement). Convert to a y-down screen with ``layout_to_screen``.
    """
    ema = _validate_ema(ema).astype(np.float64)
    if smooth and len(ema) >= 7:
        ema = savgol_filter(ema, window_length=7, polyorder=3, axis=0)
    pts = ema.reshape(len(ema), 6, 2)
    disp = pts - pts.mean(axis=0, keepdims=True)          # displacement around each channel's mean
    rms = np.sqrt((disp ** 2).mean(axis=(0, 2)))          # per-articulator RMS motion, shape (6,)
    rms = np.maximum(rms, 1e-6)
    mean_rms = float(rms.mean())
    denom = np.clip(rms, mean_rms * GAIN_CLAMP[0], mean_rms * GAIN_CLAMP[1])
    disp_scaled = disp / denom[None, :, None] * amp        # clamped articulator-motion equalization
    return ANATOMICAL_ANCHORS[None, :, :] + disp_scaled    # (T, 6, 2), y-up


def layout_to_screen(
    points: np.ndarray,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
) -> np.ndarray:
    """Convert y-up layout coords to screen pixels (y grows DOWN).

    Screen x = x0 + x * sx; screen y = y0 - y * sy. The minus on y is the
    explicit y-up -> screen-down sign flip that keeps the lips above the jaw.
    """
    screen = np.empty_like(points, dtype=np.float64)
    screen[..., 0] = x0 + points[..., 0] * sx
    screen[..., 1] = y0 - points[..., 1] * sy
    return screen


def plot_trajectories(ema: np.ndarray, out_path: str | Path, frame_rate: float = 50.0) -> Path:
    """Plot six articulators as x/y trajectory pairs and save a PNG."""
    ema = _validate_ema(ema)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(ema)) / frame_rate
    fig, axes = plt.subplots(6, 1, figsize=(12, 10), sharex=True)
    colors = {"x": "#2454a6", "y": "#c43d3d"}
    for i, ax in enumerate(axes):
        x_idx = i * 2
        y_idx = x_idx + 1
        ax.plot(t, ema[:, x_idx], color=colors["x"], linewidth=1.2, label="x")
        ax.plot(t, ema[:, y_idx], color=colors["y"], linewidth=1.2, label="y")
        ax.set_ylabel(EMA_ARTICULATORS[i].replace("_", " "))
        ax.grid(True, color="#d8d8d8", linewidth=0.6, alpha=0.8)
        if i == 0:
            ax.legend(loc="upper right", ncols=2, frameon=False)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Predicted EMA Trajectories")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Static mid-sagittal backdrop.
#
# A light-grey line drawing of the vocal tract, drawn once behind the moving
# articulators so a non-technical viewer reads "tongue is approaching the ridge"
# without labels. All coordinates live in the same y-up anchor space as
# ANATOMICAL_ANCHORS, so the backdrop registers with the moving dots. Speaker
# faces RIGHT: lips at +x, pharynx at -x, palate up top.
# ---------------------------------------------------------------------------

# Control points (front -> back / top -> bottom) for each schematic curve.
_BACKDROP_CURVES = {
    # Roof of the mouth: alveolar region -> hard-palate dome -> velum. Seated so
    # the front (ridge) sits just above the tongue-tip's closure locus.
    "hard_palate": [
        (0.98, 0.55), (0.4, 0.95), (-0.4, 1.4),
        (-1.2, 1.5), (-1.9, 1.35), (-2.4, 0.9),
    ],
    # Back wall of the pharynx, dropping from the velum toward the larynx.
    "pharynx": [
        (-2.4, 0.9), (-2.62, 0.15), (-2.72, -0.75),
        (-2.6, -1.7), (-2.25, -2.35),
    ],
    # Upper front teeth: short line hanging from the front of the palate.
    "upper_teeth": [(0.98, 0.52), (0.96, 0.02)],
    # Lower teeth + jaw bone sweeping down and back.
    "jaw": [
        (1.75, -0.7), (1.6, -1.15), (0.8, -1.75),
        (-0.4, -2.15), (-1.5, -2.2),
    ],
}

# The alveolar ridge: a small bump just behind the upper teeth, the tongue-tip
# target for /t d r l/. Drawn a touch darker so it reads as the landmark. Its
# low point sits at the top of the tongue-tip closure locus so a /t/ gesture
# reads as the tip rising to meet it.
_ALVEOLAR_RIDGE = [(0.96, 0.5), (0.72, 0.28), (0.5, 0.32), (0.44, 0.58)]
_RIDGE_TARGET = (0.55, 0.32)  # low point of the ridge, for tip-distance checks

# Outer head silhouette (very light): back of head -> crown -> forehead -> nose
# -> [lip gap] -> chin -> under-jaw -> neck. Two open strokes so the lips stay a
# gap in the profile rather than being drawn over.
_HEAD_FRONT = [
    (-0.5, 2.75), (1.2, 2.5), (2.35, 2.0),
    (3.15, 1.45), (3.05, 1.25), (2.7, 1.2),   # forehead -> nose tip -> upper lip
]
_HEAD_CHIN = [
    (2.7, -0.4), (3.0, -1.15), (2.65, -1.85),
    (1.8, -2.35), (0.5, -2.65),               # lower lip -> chin -> under-jaw
]
_HEAD_BACK = [
    (0.5, -2.65), (-1.4, -2.5), (-2.7, -1.7),
    (-3.15, -0.3), (-3.1, 1.1), (-2.2, 2.45), (-0.5, 2.75),  # neck -> back of head -> crown
]

# Lip-at-rest outlines (ellipses) centered on the lip anchors.
_UPPER_LIP_REST = ((2.35, 1.20), 0.85, 0.45)   # (center, width, height)
_LOWER_LIP_REST = ((2.35, -0.35), 0.9, 0.5)


def _smooth_curve(pts, n=160):
    """Return a smooth (x, y) polyline through control points via a B-spline."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 3:
        return pts[:, 0], pts[:, 1]
    k = min(3, len(pts) - 1)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, k=k)
    uu = np.linspace(0, 1, n)
    x, y = splev(uu, tck)
    return x, y


def draw_midsagittal_backdrop(ax):
    """Draw the static vocal-tract schematic behind the moving articulators."""
    # Outer head profile: lightest, drawn first / furthest back.
    for stroke in (_HEAD_FRONT, _HEAD_CHIN, _HEAD_BACK):
        x, y = _smooth_curve(stroke)
        ax.plot(x, y, color="#e0e0e0", linewidth=1.4, zorder=0.5, solid_capstyle="round")

    # Inner vocal-tract structures: mid grey.
    for pts in _BACKDROP_CURVES.values():
        x, y = _smooth_curve(pts)
        ax.plot(x, y, color="#bcbcbc", linewidth=1.7, zorder=0.7, solid_capstyle="round")

    # Alveolar ridge landmark: slightly darker, slightly heavier.
    x, y = _smooth_curve(_ALVEOLAR_RIDGE)
    ax.plot(x, y, color="#9a9a9a", linewidth=2.2, zorder=0.9, solid_capstyle="round")

    # Lips at rest.
    for (cx, cy), w, h in (_UPPER_LIP_REST, _LOWER_LIP_REST):
        ax.add_patch(Ellipse((cx, cy), w, h, facecolor="none",
                             edgecolor="#c8c8c8", linewidth=1.5, zorder=0.6))


def animate_midsagittal(
    ema: np.ndarray,
    audio_path: str | Path | None,
    out_path: str | Path,
    frame_rate: float = 50.0,
    fps: int = 15,
    debug: bool = False,
) -> Path:
    """Animate six EMA points over a static mid-sagittal vocal-tract backdrop.

    ``debug=True`` restores the axis ticks, gridlines, coordinate labels, and
    per-articulator text labels (a plot view); ``debug=False`` is the clean demo
    view: just the schematic mouth and the moving colored dots.
    """
    del audio_path
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Anatomically-anchored, y-up layout. matplotlib's axis is natively y-up,
    # so the layout coords render directly (lips above jaw) with no extra flip.
    points = ema_to_layout(ema)

    # Fixed limits from the anchors plus the motion budget, so the frame does
    # not rescale per clip and articulators keep their anatomical positions.
    margin = ARTICULATOR_AMP * 2.5 + 0.4
    lo = ANATOMICAL_ANCHORS.min(axis=0) - margin
    hi = ANATOMICAL_ANCHORS.max(axis=0) + margin
    xlim = (lo[0], hi[0])
    ylim = (lo[1], hi[1])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")

    if debug:
        ax.grid(True, color="#dddddd", linewidth=0.7)
        ax.set_xlabel("anterior (front of mouth) →")
        ax.set_ylabel("superior (up) →")
        ax.set_title("Predicted Mid-Sagittal Articulator Motion (schematic)")
    else:
        # Demo view: no ticks, numbers, grid, or frame -- it should read as a
        # mouth, not a plot.
        ax.axis("off")

    draw_midsagittal_backdrop(ax)

    tongue_line, = ax.plot([], [], color="#2454a6", linewidth=2.5, zorder=3)
    point_colors = ["#2454a6", "#32746d", "#d14b37", "#5e5e5e", "#8a4aa5", "#c77d2b"]
    scatter = ax.scatter(points[0, :, 0], points[0, :, 1], s=70, c=point_colors, zorder=4)

    labels = []
    if debug:
        labels = [ax.text(0, 0, name.replace("_", " "), fontsize=8, zorder=5)
                  for name in EMA_ARTICULATORS]
    time_text = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                        fontsize=9, color="#888888")

    stride = max(1, round(frame_rate / fps))
    frame_indices = np.arange(0, len(points), stride)

    def init():
        scatter.set_offsets(np.empty((0, 2)))
        tongue_line.set_data([], [])
        time_text.set_text("")
        return [scatter, tongue_line, time_text, *labels]

    def update(frame_idx: int):
        p = points[frame_idx]
        scatter.set_offsets(p)
        tongue_line.set_data(p[:3, 0], p[:3, 1])
        for label, xy in zip(labels, p):
            label.set_position((xy[0], xy[1]))
        time_text.set_text(f"{frame_idx / frame_rate:.2f}s")
        return [scatter, tongue_line, time_text, *labels]

    anim = FuncAnimation(fig, update, frames=frame_indices, init_func=init, blit=True)
    if out_path.suffix.lower() == ".gif":
        anim.save(out_path, writer=PillowWriter(fps=fps))
    else:
        anim.save(out_path, fps=fps)
    plt.close(fig)
    return out_path


def _validate_ema(ema: np.ndarray) -> np.ndarray:
    ema = np.asarray(ema, dtype=np.float32)
    if ema.ndim != 2 or ema.shape[1] != len(EMA_CHANNELS):
        raise ValueError(f"Expected EMA shape [T, 12], got {ema.shape}")
    if len(ema) == 0:
        raise ValueError("Cannot visualize empty EMA trajectories.")
    return ema
