# aai — acoustic-to-articulatory inversion, made visible

This is a research notebook, not a product. I'm exploring **articulatory
inversion**: recovering what the mouth is physically doing — tongue, jaw, lips —
from nothing but the audio of speech, and rendering it as an animated
midsagittal (side-view) mouth.

![pipeline output for "education", with caption + time cursor](outputs/education_captioned.gif)

*One line — `mouthgen samples/education.wav out.gif --caption "education"` —
turns a `.wav` into the animated mouth above (tongue, jaw, lips), with a time
cursor and caption.*

The long-term itch: if you can see the difference between *your* articulation
and a canonical target articulation for the same utterance, you have a
pronunciation-feedback tool that shows *what to move*, not just "wrong." Here
the model's prediction from real audio sits beside a synthesized canonical
target for the same word:

| model prediction (from audio) | synthetic canonical target |
|---|---|
| ![model](outputs/a_perfect_education/model/midsagittal.gif) | ![synthetic](outputs/a_perfect_education/synthetic/midsagittal.gif) |

## Current state

The exploration has stabilized into two usable pieces:

- **[`mouthgen/`](mouthgen/)** — the pipeline as a package. Audio in → EMA
  trajectories (SPARC inversion) → pose parameters (per-channel gain +
  smoothing) → animated GIF. Three separable stages; see its README.
- **[`webapp/`](webapp/)** — record or upload audio in the browser, get the
  animated mouth back, synced to playback. Dependency-free (Python stdlib HTTP +
  `mouthgen`); an optional transcript lights up a karaoke caption and a
  per-phoneme articulatory-feature HUD.

  ![webapp: "You" vs "Target" mouths side by side for "education", with the dʒ phoneme HUD lit up](docs/media/webapp.png)

  *Your articulation (left) beside the canonical target (right) for the same
  word, with a per-phoneme articulatory-feature readout — here the `dʒ` in
  "education". Run it with `python -m webapp.server` and open
  `http://127.0.0.1:8000`.*

New to articulatory data? **[`docs/ema-background.md`](docs/ema-background.md)**
explains what EMA is and what each of the 12 channels means before you read the
code.

Findings live in **[`RESULTS.md`](RESULTS.md)** — including cross-corpus
validation against MOCHA-TIMIT ground-truth EMA (tongue channels reach
|r| ≈ 0.69–0.87) and the per-channel gain result that made the animation read
as speech instead of uniform flailing.

## Repo map

```
mouthgen/        the current pipeline (library)
webapp/          browser front-end on top of mouthgen
RESULTS.md       findings, with figures
docs/            ema-background.md (start here), spec, setup
samples/         input audio used throughout
outputs/         curated results (GIFs, figures, aligned phonemes)
  diagnostics/   debugging artifacts, kept for the record
experiments/     the sediment, in chronological strata:
  01_inversion_poc/       does SPARC inversion work at all? (yes — validated)
  02_midsagittal/         first 2D midsagittal renderer
  03_synthetic_targets/   synthesizing canonical "perfect" articulations
  04_viewers/             HTML/Three.js players, superseded by webapp/
```

Each experiment folder has a short README: the question it asked, the answer,
and what (if anything) graduated into `mouthgen`. Scripts there are kept as-is
and were written to run from the repo root at the time — treat them as record,
not API.

## Open questions

- Lip channels are the weak spot of the inversion (|r| ≈ 0.3–0.5, vs ~0.87 for
  tongue tip). Coordinate-convention mismatch or genuine model limit?
- The canonical "target" articulation is currently synthesized per-utterance;
  a principled phoneme-to-pose model would generalize it.
- Validation is one 2-second MOCHA utterance; the correlation numbers need more
  clips to stabilize.
- Frame-exact phoneme alignment (MMS forced aligner) is wired up — next is
  per-phoneme articulation scoring against the target.

## Built on

- [SPARC](https://github.com/Berkeley-Speech-Group/speech-articulatory-coding)
  (`speech-articulatory-coding`, Berkeley Speech Group) — the
  acoustic-to-articulatory inversion model. This repo is downstream work on top
  of their model; all inversion credit is theirs.
- MMS forced aligner (`torchaudio` MMS_FA) — word/phoneme timing.

## Setup

See [`docs/setup.md`](docs/setup.md). Short version: Python venv,
`pip install -r requirements.lock`, then `python -m mouthgen.pipeline audio.wav out.gif`.

