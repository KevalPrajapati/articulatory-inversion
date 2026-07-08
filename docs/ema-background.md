# Background: what EMA is, and what each number means

This doc explains the data everything else in the repo operates on. If you've
never worked with articulatory data, read this first — the rest of the code
assumes it.

## What EMA is

**EMA** = Electromagnetic Articulography. It's a lab technique for measuring
where the speech articulators are while someone talks. Small sensor coils are
glued to the tongue, lips, and jaw; a surrounding electromagnetic field induces
currents in the coils, and from those you recover each sensor's position over
time. The output is a set of moving points — the mouth's internal choreography,
sampled frame by frame.

EMA is the *ground truth* for how speech is physically produced. The problem is
that collecting it requires a lab, a subject, and coils glued inside a mouth.
You can't get it from a podcast or a voice memo.

**Acoustic-to-articulatory inversion (AAI)** is the inverse problem: given only
the audio, predict the EMA that must have produced it. That's what
[SPARC](https://github.com/Berkeley-Speech-Group/speech-articulatory-coding)
does, and what this repo is built on. Audio in → predicted sensor trajectories
out, no coils required. Inversion is genuinely hard because it's
*many-to-one-ish*: different articulations can produce similar-sounding audio
(the classic example is a bilabial /b/ vs /p/ differing mostly in voicing, not
tongue shape), so the model is inferring hidden state, not reading it off.

## The 12 channels

SPARC's `en` model returns a `[T, 12]` array at ~50 Hz (one row per ~20 ms
frame). The 12 columns are **6 sensors × 2 coordinates** — this is a
*midsagittal* (side-view) model, so each sensor has an x (front↔back, toward the
lips vs the throat) and a y (up↔down) but no left-right. In this repo's code the
column order is fixed as (`mouthgen/io_utils.py`):

| # | name | sensor | axis | what it captures |
|---|------|--------|------|------------------|
| 0 | `TD_x` | tongue dorsum | front↔back | back of the tongue, e.g. /k g/ constriction |
| 1 | `TD_y` | tongue dorsum | up↔down | |
| 2 | `TB_x` | tongue body | front↔back | mid-tongue, vowel backness |
| 3 | `TB_y` | tongue body | up↔down | vowel height |
| 4 | `TT_x` | tongue tip | front↔back | /t d s z n l/ — the busiest sensor |
| 5 | `TT_y` | tongue tip | up↔down | tip raising to the alveolar ridge |
| 6 | `LI_x` | lower incisor | front↔back | jaw (the tooth tracks jaw opening) |
| 7 | `LI_y` | lower incisor | up↔down | jaw height — how open the mouth is |
| 8 | `UL_x` | upper lip | front↔back | lip protrusion, e.g. /w/ or rounded vowels |
| 9 | `UL_y` | upper lip | up↔down | |
| 10 | `LL_x` | lower lip | front↔back | |
| 11 | `LL_y` | lower lip | up↔down | lip closing for /p b m/ |

Reading a single row is reading a *pose*: a snapshot of the whole vocal tract at
one instant. Reading a column down the rows is reading one articulator's
*trajectory* through the utterance.

### A worked example

Say "tea" (/tiː/). In the predicted EMA you should see, in order:

1. **/t/** — `TT_y` spikes up (tongue tip hits the alveolar ridge) then releases.
2. **/iː/** — `TB_y` rises and `TB_x` moves forward (high front vowel); the tip
   drops back down.

If those two events don't show up in the tongue channels, either the audio is
bad or the inversion failed — which is exactly the kind of check `RESULTS.md`
formalizes against real MOCHA-TIMIT sensors.

## What the numbers are *not*

A crucial gotcha, and the source of the biggest bug in this project. **The raw
values are not millimeters and not screen pixels.** They live in SPARC's own
normalized, speaker-relative coordinate space. Two consequences:

- **Absolute position is not meaningful across speakers**; *relative motion* is.
  You care that `TT_y` went up by a lot, not that it equals 3.4.
- **The amplitude of motion differs wildly by channel**, and this is physical:
  the tongue tip and jaw sweep large distances, the upper lip barely moves. If
  you naively scale all 12 channels by one global factor to draw them, every
  articulator flails with equal energy and the animation looks like static, not
  speech. This is the "everything flailing" bug.

The fix, in `mouthgen/postprocess.py`, is a **per-channel gain vector** that
restores the natural amplitude hierarchy before rendering:

```python
K = 3.0                       # global scale
REL = {"TD_x": 0.65, "TD_y": 0.55, "TB_x": 0.85, "TB_y": 0.80,
       "TT_x": 1.00, "TT_y": 1.10,   # tongue tip: full amplitude
       "LI_x": 0.28, "LI_y": 0.82,   # jaw: strong vertical
       "UL_x": 0.15, "UL_y": 0.22,   # upper lip: almost still
       "LL_x": 0.28, "LL_y": 0.73}   # lower lip: does the closing
```

Each channel's contribution is `value * K * REL[channel]`. The `REL` weights
aren't tuned for looks — they encode articulatory phonetics: tongue tip ≈ 1.0
(reference), upper lip ≈ 0.15–0.22 (barely moves), jaw and lower lip strong in
y (they do the opening and closing). See `outputs/gain_compare.gif` for
before/after.

## From EMA to a drawable pose

The 12 EMA channels don't map one-to-one onto a drawing. `postprocess.py`
smooths them (Gaussian, σ=1.1, on top of the Savitzky-Golay smoothing already
applied at inversion time) and reduces them to **7 pose parameters** the
renderer understands:

`jaw, tipx, tipy, dors, body, blade, gap`

— jaw opening, tongue-tip x/y, dorsum and body height, blade (interpolated
between body and tip), and lip aperture `gap` (computed from the upper/lower lip
y difference against a rest aperture). Each is derived as a *deviation from a
rest pose* times the gain above, then clipped to an anatomically plausible
range. That deviation-from-rest framing is what keeps the mouth anchored to
sane anatomy (upper lip above lower lip above jaw) instead of drifting.

## Why the lips are the hard part

Throughout `RESULTS.md` the lip channels validate worst (|r| ≈ 0.3–0.5 vs
~0.87 for the tongue tip). Two reasons worth knowing: lip motion has smaller
amplitude so there's less signal to recover, and the lab coordinate conventions
for lips differ between corpora (MOCHA vs SPARC's Haskins training data). This
is consistent with the AAI literature generally — tongue is the accent- and
intelligibility-relevant signal and inverts well; lips are where everyone
struggles.

## Glossary

- **Articulator** — a movable part of the vocal tract (tongue, lips, jaw, velum).
- **Midsagittal** — the vertical plane splitting the head into left/right; a
  side-view slice. This model is 2D midsagittal, hence x/y only.
- **Alveolar ridge** — the bump behind the upper teeth; the target for /t d s/.
- **Bilabial / labiodental** — made with two lips (/p b m/) vs lip-and-teeth
  (/f v/).
- **Frame** — one ~20 ms time step; the model runs at ~50 Hz.
