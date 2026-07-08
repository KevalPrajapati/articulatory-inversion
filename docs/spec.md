# Spec: Acoustic-to-Articulatory Inversion — Proof of Concept

**Goal of this doc:** hand to a coding agent. Build *one* thing only — a working pipeline that takes a recorded `.wav` of speech and outputs the inferred articulator trajectories (tongue / lips / jaw positions over time), plus a basic visualization to eyeball that the output is sane. **No app, no UI, no accent logic, no phoneme detection.** Just: audio in → articulation out → plot.

If this works, it de-risks the entire downstream project. That is the only job here.

---

## 0. What "articulation output" concretely means

The model outputs **EMA (electromagnetic articulography) trajectories**: a time series of 2D coordinates for a set of fixed points on the vocal tract. Standard 12-dimensional output, one (x, y) pair per articulator, sampled at ~50–200 Hz:

| Index | Articulator | Coord |
|-------|-------------|-------|
| 0,1 | Tongue dorsum | x, y |
| 2,3 | Tongue body | x, y |
| 4,5 | Tongue tip | x, y |
| 6,7 | Lower incisor (jaw) | x, y |
| 8,9 | Upper lip | x, y |
| 10,11 | Lower lip | x, y |

So for a 2-second clip at 50 Hz you get a `[100, 12]` array. That array **is** the deliverable. Everything else is plumbing and sanity-checking.

> Note the exact index order differs slightly between repos. Always read the target repo's README for its ordering and document whichever you use. Do not assume.

---

## 1. Pick the backbone repo

Two viable starting points. **Try Option A first; fall back to B if env setup fights you.**

### Option A (recommended) — `haoyunlf/aai`
- URL: https://github.com/haoyunlf/aai
- Why: HuBERT/wav2vec2/MMS self-supervised features → EMA. Explicitly built around *cross-lingual* inversion (the paper studies transferring English-trained AAI to another language). This is the most aligned with the eventual L2 (non-native) direction, so starting here avoids a later migration.
- Trained on Haskins English EMA data. Has preprocessing scripts (`Preprocessing/preprocessing_haskins.py`).

### Option B (fast-demo fallback) — `articulatory/articulatory` (Berkeley)
- URL: https://github.com/articulatory/articulatory
- Why: ships a ready linear speech-to-EMA inference path: `egs/ema/voc1/local/linear_inference.py`, with downloadable weights linked in the README. Fastest possible "audio → 12-dim EMA" with the least training.
- EMA feature order (from README, verify): tongue dorsum x,y; tongue body x,y; tongue tip x,y; lower incisor x,y; upper lip x,y; lower lip x,y.
- Also has stronger non-linear models (HiFi-CAR autoregressive) if the linear one looks too rough.

### Also acceptable
- `bootphon/articulatory_inversion` (https://github.com/bootphon/articulatory_inversion) — MFCC-based, speaker-independent, drop-wavs-in-a-folder prediction mode. Older (MFCC not SSL features) but very simple to run. Good third fallback.

**Decision rule:** the agent should get *any one* of these producing a `[T, 12]` array from a wav before doing anything else. Don't perfect the model. Get a number out.

---

## 2. Environment

- Python 3.10+ in a fresh virtualenv or conda env.
- GPU strongly preferred (HuBERT inference). CPU works for short clips, just slow.
- Core deps will include: `torch`, `torchaudio`, `numpy`, `scipy`, `matplotlib`, and `transformers` (for HuBERT/wav2vec2 feature extraction if the repo uses HF models). Install per the chosen repo's `requirements.txt` / `setup.py` first, then add anything missing.
- Pin versions once it works. Record exact versions in a `requirements.lock`.

**Deliverable for this step:** a `README_SETUP.md` with the exact commands that reproduce a working env from scratch.

---

## 3. Input contract

- Accept a mono `.wav`.
- Resample to the rate the model expects (**16 kHz** for HuBERT/wav2vec2-based models; check repo).
- Normalize amplitude; trim leading/trailing silence (optional, `librosa.effects.trim`).
- Handle arbitrary length by chunking if needed, but for the PoC a 1–4 second clip is fine.

Write a single function:

```python
def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Return mono float32 waveform at target_sr."""
```

---

## 4. The core function (the whole point)

```python
def invert(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Acoustic-to-articulatory inversion.
    Input:  waveform [num_samples], float32, at sr.
    Output: EMA trajectories [T, 12], where T is frames (~50-200 Hz),
            12 = 6 articulators x (x, y).
    """
```

Internally this will: extract SSL features (HuBERT/wav2vec2) or MFCCs depending on repo → run the loaded inversion model → return the trajectory array. Reuse the repo's own inference code; wrap it in this clean signature. Do **not** rewrite the model.

Also expose the per-dimension labels so downstream code knows what each column is:

```python
EMA_CHANNELS = [
    "tongue_dorsum_x", "tongue_dorsum_y",
    "tongue_body_x",   "tongue_body_y",
    "tongue_tip_x",    "tongue_tip_y",
    "lower_incisor_x", "lower_incisor_y",
    "upper_lip_x",     "upper_lip_y",
    "lower_lip_x",     "lower_lip_y",
]  # ADJUST to match the chosen repo's actual ordering
```

---

## 5. Sanity-check / visualization (how we know it works)

Two checks, both required.

### 5a. Trajectory plot
Plot all 12 channels over time (or 6 subplots, x/y per articulator). Save to PNG. We're looking for smooth, continuous curves that move during speech and settle during silence — not noise, not flat lines.

```python
def plot_trajectories(ema: np.ndarray, out_path: str): ...
```

### 5b. Mid-sagittal animation (the convincing one)
Treat each articulator's (x, y) as a point in the mid-sagittal plane. Animate the 6 points over time (matplotlib `FuncAnimation` → mp4/gif). Optionally connect tongue dorsum→body→tip into a tongue contour line. Play it alongside the audio.

What "working" looks like: when the clip says a word with a clear tongue gesture (e.g. "tea" — tongue tip rises to the alveolar ridge; "ah" — tongue low and back), the animation visibly shows that gesture. This visual is also your first investor/Jose demo artifact.

```python
def animate_midsagittal(ema: np.ndarray, audio_path: str, out_path: str): ...
```

---

## 6. Validation against ground truth (do this if data is handy, skip if blocking)

The repos ship with held-out EMA test data (Haskins / MNGU0 / MOCHA). For a stronger result:
- Run `invert()` on a test wav that has real measured EMA.
- Compute **Pearson correlation** per channel between predicted and true trajectories, then average.
- Reference: good native models land around **0.8–0.85** mean correlation. Anything in 0.6+ on first try means the pipeline is wired correctly.

This number is the headline metric for the whole PoC. Print it. If the repo already has a `test.py` that does this (bootphon does), just use it.

---

## 7. Deliverables checklist

1. `README_SETUP.md` — reproducible env from scratch.
2. `invert.py` — exposes `load_audio()`, `invert()`, `EMA_CHANNELS`.
3. `visualize.py` — `plot_trajectories()`, `animate_midsagittal()`.
4. `run_demo.py` — end-to-end: takes a wav path on CLI, writes the trajectory PNG, the animation mp4/gif, and (if ground truth available) prints mean Pearson correlation.
5. 3–5 sample outputs: feed in a few short clips (a vowel, a word with a strong tongue-tip sound, a full sentence) and commit the resulting PNG + animation so results are inspectable without rerunning.
6. A short `RESULTS.md`: which repo/weights were used, the EMA channel ordering actually used, the correlation number if obtained, and one paragraph of honest assessment — does the output look physically plausible, where does it look wrong.

---

## 8. Explicit non-goals (do not build these now)

- No microphone capture / live audio. File in, file out.
- No phoneme recognition, no "is this pronunciation correct" logic.
- No comparison-to-target / accent feedback.
- No web or mobile UI.
- No non-native / L2 handling. Native-trained model on whatever audio is fine for now; we expect it to be weaker on accented input and that's a *later* problem.
- No fine-tuning, no new training. Use pretrained weights as-is. (Training on EMA-MAE for L2 is a future, separate spec.)

---

## 9. Known pitfalls to flag to the agent

- **Feature rate mismatch:** SSL features come out ~50 Hz; EMA ground truth may be 100–200 Hz. The repo handles resampling/interpolation internally — don't double-resample. If trajectories look time-compressed/stretched vs audio, this is the cause.
- **EMA channel ordering varies by repo.** Confirm from the repo, not from this doc. Mislabeled channels = a tongue-tip plot that's actually the lower lip.
- **Normalization:** EMA values are usually normalized (per-speaker or per-file). Predicted values will be in normalized space, not millimeters. Fine for visualization; just don't claim physical units.
- **Out-of-distribution audio:** these models are trained on clean read speech from a few native speakers. Noisy mic audio or strong accents may give degraded/implausible output. For the PoC, use clean clips.
- **Weights download links** are in the repo READMEs and may rot. If a link is dead, check the repo issues/releases or fall back to the next repo option.

---

## 10. Success criterion (one line)

> Running `python run_demo.py samples/tea.wav` produces a mid-sagittal animation in which the tongue tip visibly rises during "tea", plus a printed mean Pearson correlation ≥ ~0.6 against held-out ground truth. That's the PoC done.
