# 01 — inversion PoC

**Question:** can SPARC's `en` model recover plausible articulator trajectories
from a plain `.wav`, and how do we know the output isn't garbage?

**Answer:** yes. `invert.py` wraps SPARC's `encode()` (skipping its
synthesis-only components) to return `[T, 12]` EMA at 50 Hz. `validate.py`
compares predictions against real measured EMA sensors from MOCHA-TIMIT
(`samples/mocha_fsew0_001.ema`): tongue channels reach |r| ≈ 0.69–0.87
cross-corpus, and lag/DTW analysis showed the timing is already
frame-synchronous. Full numbers in the root `RESULTS.md`.

Files:
- `invert.py` — the SPARC wrapper (this is what later became `mouthgen/inversion.py`)
- `invert_checkpoint1.py` — earlier attempt, kept for the record
- `probe.py` — poking at SPARC's actual `encode()` return structure
- `validate.py` — MOCHA-TIMIT ground-truth comparison (Pearson r, best-lag, DTW)
- `run_demo.py` — end-to-end: wav → npy + trajectory plot + crude animation
- `ema_out.csv`, `probe_ema.npy` — intermediates from those runs

Scripts were written to run from the repo root; imports between them
(`run_demo.py` imports `invert` and `visualize`) reflect the old flat layout.
