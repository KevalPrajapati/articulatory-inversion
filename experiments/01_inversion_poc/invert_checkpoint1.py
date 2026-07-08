"""Checkpoint 1: wav -> SPARC inversion -> Savitzky-Golay smoothing -> CSV.

Uses the inversion-only model load_model("feature_extraction"). Prints
per-channel min/max and a segment analysis that identifies which channel is
which articulator by *where* it moves (/t/=tongue tip, /k/=tongue dorsum,
/p/=lips).
"""
import sys
import csv
import numpy as np
import soundfile as sf
from scipy.signal import savgol_filter
from sparc import load_model

WAV = sys.argv[1] if len(sys.argv) > 1 else "samples/tata_kaka_papa.wav"
OUT_CSV = sys.argv[2] if len(sys.argv) > 2 else "ema_out.csv"

# Candidate MNGU0/SPARC channel order (pairs of x,y). Verified empirically below.
CANDIDATE_NAMES = [
    "TD_x", "TD_y",  # tongue dorsum
    "TB_x", "TB_y",  # tongue body
    "TT_x", "TT_y",  # tongue tip
    "LI_x", "LI_y",  # lower incisor (jaw)
    "UL_x", "UL_y",  # upper lip
    "LL_x", "LL_y",  # lower lip
]

model = load_model("feature_extraction", device="cpu")
out = model.encode(WAV)
ema = out["ema"].astype(np.float64)          # (frames, 12)
n_frames, n_chan = ema.shape

# --- Savitzky-Golay smoothing per channel ---
win = 7 if n_frames >= 7 else (n_frames // 2 * 2 - 1)
ema_s = np.empty_like(ema)
for c in range(n_chan):
    ema_s[:, c] = savgol_filter(ema[:, c], window_length=win, polyorder=3)

# --- health checks ---
assert not np.isnan(ema_s).any(), "NaNs present!"
ranges = ema_s.max(0) - ema_s.min(0)
flat = np.where(ranges < 1e-3)[0]

info = sf.info(WAV)
print(f"wav={WAV}  frames={n_frames}  channels={n_chan}  savgol_window={win}")
print(f"frame_rate={n_frames/(info.frames/info.samplerate):.2f} Hz")
print(f"NaNs: {np.isnan(ema_s).any()}   flat channels(<1e-3): {list(flat) if len(flat) else 'none'}")

print("\nper-channel (smoothed) min / max / range:")
for c in range(n_chan):
    print(f"  ch{c:2d} {CANDIDATE_NAMES[c]:5s}: min={ema_s[:,c].min():+.4f} "
          f"max={ema_s[:,c].max():+.4f} range={ranges[c]:.4f}")

# --- segment analysis: split into 3 equal thirds (tata | kaka | papa) ---
thirds = np.array_split(np.arange(n_frames), 3)
labels = ["tata(/t/)", "kaka(/k/)", "papa(/p/)"]
vel = np.abs(np.diff(ema_s, axis=0, prepend=ema_s[:1]))
print("\nper-segment mean |velocity| per channel (which channel fires when):")
print("  ch name    " + "".join(f"{l:>12s}" for l in labels) + "   peak_seg")
seg_energy = np.zeros((n_chan, 3))
for c in range(n_chan):
    for si, idx in enumerate(thirds):
        seg_energy[c, si] = vel[idx, c].mean()
    peak = labels[int(seg_energy[c].argmax())]
    print(f"  ch{c:2d} {CANDIDATE_NAMES[c]:5s} " +
          "".join(f"{seg_energy[c,si]:12.4f}" for si in range(3)) + f"   {peak}")

# --- write CSV (frames x 12) ---
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(CANDIDATE_NAMES)
    for r in range(n_frames):
        w.writerow([f"{ema_s[r,c]:.6f}" for c in range(n_chan)])
print(f"\nwrote {OUT_CSV} ({n_frames} x {n_chan})")
np.save("ema_smoothed.npy", ema_s)
