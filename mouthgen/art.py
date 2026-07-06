"""Midsagittal head artwork (drawing only, no data).

Lifted from ../perfect_mouth.py so this package is self-contained. `draw(ax, pose)`
renders one frame of the textbook sagittal head given a pose dict with keys:
    jaw, tipx, tipy, dors, body, blade, gap
Nothing here knows about EMA or SPARC — it is pure artwork.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------- palette ---------------------------------------------------------
BG = "#f4efe6"; INK = "#4a3b34"; SKIN = "#f7e9d8"
TONGUE = "#e08894"; TONGUE_E = "#c25f6d"; TEETH = "#ffffff"; LIP = "#d07a7d"; PAL = "#efd9c4"

# ---------- fixed anatomy (upper tract; jaw parts added per-frame) ----------
ROOF = [[38, 50], [40, 57], [45, 63], [54, 66], [62, 64], [68, 60], [71, 57]]
RIDGE = [71, 57]
PHARYNX = [[38, 50], [38, 40], [40, 30], [43, 22]]
UP_TEETH = [[72, 56], [73, 49]]
UP_LIP = [85, 55]

# default rest pose (used by callers that want a neutral frame)
REST_POSE = dict(jaw=.30, tipx=71, tipy=49, dors=49, body=47, blade=47, gap=5)


def catmull(cps, seg=26, closed=False):
    cps = np.asarray(cps, float)
    if closed:
        cps = np.vstack([cps[-1], cps, cps[0], cps[1]])
    else:
        cps = np.vstack([2 * cps[0] - cps[1], cps, 2 * cps[-1] - cps[-2]])
    out = []
    for i in range(1, len(cps) - 2):
        p0, p1, p2, p3 = cps[i - 1], cps[i], cps[i + 1], cps[i + 2]
        for t in np.linspace(0, 1, seg, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(cps[-2])
    return np.array(out)


def draw(ax, p, cap=""):
    """Render one frame. `p` is a pose dict (see module docstring)."""
    ax.clear(); ax.set_facecolor(BG)
    jd = 15 * p["jaw"]                                   # jaw drop
    ulx, uly = UP_LIP
    llx, lly = ulx - 0.5, uly - p["gap"] - jd * 0.35     # lower lip: aperture + jaw

    # ---- outer head silhouette (smooth closed curve) ----
    head = [[50, 112], [66, 108], [74, 98], [77, 86],
            [77, 76], [92, 66], [86, 62], [82, 59],
            [ulx, uly + 1.5], [ulx + 1, uly - 0.5],
            [llx + 1, lly - 0.5], [llx, lly - 2.0],
            [80, 30 - jd], [70, 22 - jd], [57, 20 - jd],
            [48, 24], [45, 10], [30, 10],
            [16, 40], [17, 74], [30, 100]]
    H = catmull(head, seg=20, closed=True)
    ax.add_patch(plt.Polygon(H, closed=True, facecolor=SKIN, edgecolor=INK, lw=2.5, zorder=1))

    # ---- palate + pharynx ----
    roof = catmull(ROOF, seg=26)
    ax.plot(roof[:, 0], roof[:, 1], color=INK, lw=2.2, zorder=4)
    ph = catmull(PHARYNX, seg=16)
    ax.plot(ph[:, 0], ph[:, 1], color=INK, lw=2.2, zorder=4)
    ax.plot(*RIDGE, 'o', ms=3.5, color=INK, zorder=5)

    # ---- tongue (smooth filled body) ----
    root = [40, 40 - jd * 0.4]
    surf = [root, [45, p["dors"] - 5], [50, p["dors"]], [58, p["body"]],
            [65, p["blade"]], [p["tipx"], p["tipy"]]]
    surf = catmull(surf, seg=30)
    floor = 32 - jd * 0.5
    under = catmull([[p["tipx"], p["tipy"] - 1.5], [p["tipx"] - 3, floor + 3],
                     [55, floor], [46, floor + 1], [40, floor + 4], root], seg=22)
    body = np.vstack([surf, under])
    ax.add_patch(plt.Polygon(body, closed=True, facecolor=TONGUE, edgecolor=TONGUE_E, lw=2, zorder=3))

    # ---- teeth ----
    ax.plot([UP_TEETH[0][0], UP_TEETH[1][0]], [UP_TEETH[0][1], UP_TEETH[1][1]],
            color=TEETH, lw=5, zorder=6, solid_capstyle="round")
    ax.plot([72.5, 73], [lly + 7, lly + 2], color=TEETH, lw=5, zorder=6, solid_capstyle="round")

    # ---- lips (seal when gap -> 0) ----
    ax.add_patch(plt.Circle((ulx + 0.5, uly + 0.5), 2.4, color=LIP, zorder=7, ec=INK, lw=1))
    ax.add_patch(plt.Circle((llx + 0.5, lly - 0.5), 2.6, color=LIP, zorder=7, ec=INK, lw=1))

    ax.set_xlim(10, 100); ax.set_ylim(4, 116); ax.set_aspect("equal"); ax.axis("off")
    if cap:
        ax.text(60, 8, cap, ha="center", color=INK, fontsize=30, fontweight="bold",
                family="DejaVu Sans")
