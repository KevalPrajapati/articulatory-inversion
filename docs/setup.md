# Setup

This project uses Berkeley Speech Group's SPARC package
(`speech-articulatory-coding`) to predict 12-channel EMA articulator
trajectories from speech audio, then renders them. New to the data model? Read
[`ema-background.md`](ema-background.md) first.

## Environment

From the repo root:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e .            # core pipeline (audio -> EMA -> GIF)
pip install -e ".[align]"   # + forced alignment for captions/phoneme HUD
```

`requirements.lock` holds the exact pinned versions the results were produced
with; `pip install -r requirements.lock` if you want to reproduce that
environment precisely.

The first run downloads the SPARC weights from Hugging Face plus
`microsoft/wavlm-large`, so expect a slow first invocation and several GB of
cache. Everything runs fine on CPU.

## Run the pipeline

Audio in → animated midsagittal-mouth GIF out:

```bash
mouthgen samples/tea.wav out.gif                      # console entry point
python -m mouthgen.pipeline samples/tea.wav out.gif   # equivalent
mouthgen samples/tea.wav out.gif --caption "tea"
mouthgen samples/tea.wav out.gif --save-intermediates
```

`--save-intermediates` also drops the EMA and pose arrays so you can inspect the
stages. Each stage is runnable on its own — see [`../mouthgen/README.md`](../mouthgen/README.md).

## Run the webapp

Record or upload audio in the browser and watch the mouth animate, synced to
playback:

```bash
python -m webapp.server          # loads the SPARC model once, then serves
# open http://127.0.0.1:8000
```

## EMA channel order

The inversion returns a `[T, 12]` array at ~50 Hz. Column order (see
`mouthgen/io_utils.py`): tongue dorsum x/y, tongue body x/y, tongue tip x/y,
lower incisor (jaw) x/y, upper lip x/y, lower lip x/y. Values are normalized
model outputs, **not** physical millimeters — [`ema-background.md`](ema-background.md)
explains why that matters.

## Older exploration

The scripts under [`../experiments/`](../experiments/) (the Three.js viewer,
the standalone HTML players, the per-utterance target generators) were written
against the earlier flat repo layout and are kept as a record, not a supported
path. Each experiment folder has its own README.
