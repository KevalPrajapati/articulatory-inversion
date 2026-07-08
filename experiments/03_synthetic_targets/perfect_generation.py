"""Data-driven 'perfect mouth': the textbook sagittal head from perfect_mouth.py,
but every frame is posed by the REAL SPARC-EMA of the gt_4446 utterance
("I don't drink it myself but I like to see it behave when it's poured").

Reuses perfect_mouth.draw() for all the artwork; only the pose comes from data.
Pose params (jaw / tipx / tipy / dors / body / blade / gap) are built from the
per-channel gained + smoothed EMA deviations from rest — same gain (K*REL) and
smoothing (sigma) as render_midsagittal.py.

  python perfect_generation.py   -> outputs/perfect_generation.gif
"""
import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import gaussian_filter1d
import perfect_mouth as pm            # reuse draw(), catmull(), palette, anatomy

CSV = "outputs/gt_4446_2273_000021_000001_ema.csv"
FR  = 49.7
SENTENCE = "I don't drink it myself but I like to see it behave when it's poured"

# --- same gain/smoothing pipeline as render_midsagittal.py -----------------
K = 3
REL = {"TD_x":0.65,"TD_y":0.55,"TB_x":0.85,"TB_y":0.80,"TT_x":1.00,"TT_y":1.10,
       "LI_x":0.28,"LI_y":0.82,"UL_x":0.15,"UL_y":0.22,"LL_x":0.28,"LL_y":0.73}
SMOOTH_SIGMA = 1.1
# EMA rest (model mm) -> matches render_midsagittal REST for aperture baseline
REST_UL_y, REST_LL_y = 2.0, -4.0        # rest aperture = 6

rows = list(csv.reader(open(CSV))); names = rows[0]
D = np.array([[float(x) for x in r] for r in rows[1:]])
col = {n:i for i,n in enumerate(names)}
N = len(D)
D = gaussian_filter1d(D, sigma=SMOOTH_SIGMA, axis=0, mode="nearest")

def dev(ch, i):                          # gained deviation-from-rest at frame i
    return D[i, col[ch]] * K * REL[ch]

LIP_V = 1.0   # no lip exaggeration: lips shown at the same true SPARC scale as tongue/jaw

def pose(i):
    """Map EMA deviations onto perfect_mouth pose params, around its rest pose."""
    # tongue: heights from TD/TB/TT-y, tip fore/aft from TT-x
    dors  = 49 + dev("TD_y", i)
    body  = 47 + dev("TB_y", i)
    tipy  = 49 + dev("TT_y", i)
    blade = 47 + 0.5*(dev("TB_y", i) + dev("TT_y", i))
    tipx  = 71 + dev("TT_x", i)
    # jaw: lower incisor drop (LI_y down -> jaw opens)
    jaw = 0.30 - dev("LI_y", i) * 0.06
    # lips: DRIVEN INDEPENDENTLY so /f,v/ (lower-lip-only) differ from bilabials
    ul_dy = dev("UL_y", i) * LIP_V           # upper lip vertical
    ll_dy = dev("LL_y", i) * LIP_V           # lower lip vertical
    ul_dx = dev("UL_x", i); ll_dx = dev("LL_x", i)
    clip = lambda v,lo,hi: float(np.clip(v,lo,hi))
    return dict(jaw=clip(jaw,0.02,1.0), tipx=clip(tipx,62,74), tipy=clip(tipy,40,58),
                dors=clip(dors,40,64), body=clip(body,40,58), blade=clip(blade,40,58),
                ul_dy=clip(ul_dy,-4,5), ll_dy=clip(ll_dy,-6,6),
                ul_dx=clip(ul_dx,-2,2), ll_dx=clip(ll_dx,-3,3))

# ---- render ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6,7)); fig.set_facecolor(pm.BG)

def frame(i):
    pm.draw(ax, pose(i))
    ax.set_ylim(4, 128)               # headroom above the crown for caption/HUD
    # sentence subtitle + time cursor
    ax.text(55, 124, SENTENCE, ha="center", va="center", color=pm.INK,
            fontsize=8.5, family="DejaVu Sans")
    frac = i/(N-1)
    ax.plot([18, 92], [118, 118], color="#d8cbb8", lw=3, solid_capstyle="round", zorder=20)
    ax.plot([18, 18+frac*74], [118,118], color=pm.TONGUE_E, lw=3, solid_capstyle="round", zorder=21)
    ax.text(92, 113, f"{i/FR:0.2f}s", ha="right", va="center", color=pm.INK, fontsize=8)

anim = FuncAnimation(fig, frame, frames=range(N), interval=1000/FR)
anim.save("outputs/perfect_generation.gif", writer=PillowWriter(fps=50), dpi=80)
plt.close(fig)
print(f"wrote outputs/perfect_generation.gif ({N} frames @ {FR:.1f}Hz)")
