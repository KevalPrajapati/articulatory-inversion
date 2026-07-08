# 03 — synthetic canonical targets

**Question:** to compare a speaker's articulation against a "correct" one, you
need a canonical target. Can we *synthesize* an idealized articulation for a
given utterance instead of recording a reference speaker?

**Answer:** yes, per-utterance: hand-shaped pose sequences built from phoneme
timing (e.g. "education"), rendered through the same midsagittal drawing code
so model output and target are directly comparable side-by-side. The
`outputs/a_perfect_education/` and `outputs/education/` folders hold the
model-vs-synthetic comparisons; `perfect_generation.gif` / `perfect_mouth.gif`
are the flagship renders.

This line of work graduated into **`mouthgen/canonical.py`**. The open problem
(see root README) is replacing per-utterance hand-shaping with a general
phoneme-to-pose model.

Files:
- `perfect_generation.py`, `perfect_mouth.py` — the data-driven "perfect mouth"
  built from the gt_4446 reference utterance
- `generate_education_target.py`, `generate_perfect_education_target.py`,
  `generate_think_american_target.py` — per-utterance target synthesis
- `visualize_perfect.py` — comparison rendering
