"""Checkpoint 0: introspect the real SPARC inversion-only output structure."""
import sys
import numpy as np
from sparc import load_model

WAV = sys.argv[1] if len(sys.argv) > 1 else "samples/mocha_fsew0_001.wav"

# feature_extraction = inversion-only model. Force CPU (no CUDA on this Mac).
model = load_model("feature_extraction", device="cpu")

out = model.encode(WAV)

print("=== top-level output ===")
print("type:", type(out))
if isinstance(out, dict):
    for k, v in out.items():
        if isinstance(v, np.ndarray):
            print(f"  {k:12s} ndarray shape={v.shape} dtype={v.dtype}")
        else:
            print(f"  {k:12s} {type(v).__name__} = {v}")

ema = out["ema"]
print("\n=== ema ===")
print("shape:", ema.shape, "dtype:", ema.dtype)
n_frames, n_chan = ema.shape
dur = sf_dur = None
import soundfile as sf
info = sf.info(WAV)
dur = info.frames / info.samplerate
print(f"audio duration: {dur:.3f}s -> frame rate = {n_frames/dur:.2f} Hz  ({n_frames} frames)")

print("\n=== per-channel min/mean/max ===")
for c in range(n_chan):
    col = ema[:, c]
    print(f"  ch{c:2d}: min={col.min():+.4f} mean={col.mean():+.4f} max={col.max():+.4f} range={col.max()-col.min():.4f}")

# Save raw for inspection
np.save("probe_ema.npy", ema)
print("\nsaved probe_ema.npy")
