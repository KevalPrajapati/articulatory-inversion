# mouthgen

Audio → articulatory-EMA → talking midsagittal-mouth GIF.

This is the `perfect_generation.gif` process turned into a reusable, general
pipeline. Give it any speech audio file and it produces the animated sagittal
mouth. The three stages are fully separable so you can run — and swap — each on
its own.

## Pipeline

```
audio.(wav|mp3|flac|...)
      │  stage 1: inversion       SPARC acoustic→articulatory + savgol smoothing
      ▼
   EMA (T,12)                     TD/TB/TT/jaw/upper-lip/lower-lip × (x,y)
      │  stage 2: postprocess     per-channel gain (K*REL) + Gaussian smoothing
      ▼                           → maps to pose params
   poses (T,7)                    jaw, tipx, tipy, dors, body, blade, gap
      │  stage 3: render          draw sagittal head per frame + subtitle/HUD
      ▼
    out.gif
```

Two design points inherited from the original (don't undo them):
- **Per-channel gain** `K * REL` (stage 2) — a single global gain made every
  articulator flail equally; the `REL` vector restores the amplitude hierarchy
  (tongue tip/jaw move a lot, upper lip barely) that makes motion read as speech.
- **Temporal smoothing** — savgol on raw EMA (stage 1) + Gaussian `sigma=1.1` on
  the gained signal (stage 2) to kill frame-to-frame jitter.

## Run it all at once

```bash
source venv/bin/activate
python -m mouthgen.pipeline audio.wav out.gif --caption "optional subtitle text"
# add --save-intermediates to also drop out_ema.npz and out_poses.npz
```

## Run each stage separately

```bash
# 1) audio -> EMA  (npz carries names + fps; use --csv for a human-readable dump)
python -m mouthgen.inversion audio.wav ema.npz

# 2) EMA -> poses  (gain + smoothing; --fps required only if EMA is a .csv)
python -m mouthgen.postprocess ema.npz poses.npz --caption "..."

# 3) poses -> GIF
python -m mouthgen.render poses.npz out.gif
```

Because the boundaries are plain `.npz` files you can stop after any stage,
inspect/tweak the array, and resume — e.g. hand-edit poses, or feed EMA from a
different source into stage 2.

## Use from Python

```python
from mouthgen import invert, ema_to_poses, render, generate

generate("audio.wav", "out.gif", caption="hello")           # end to end
# or piecemeal:
ema, fps = invert("audio.wav")
poses    = ema_to_poses(ema, ["TD_x","TD_y",...])            # io_utils.EMA_NAMES
render(poses, fps, "out.gif", caption="hello")
```

## Tuning knobs

| Knob | Where | Default | Effect |
|------|-------|---------|--------|
| `-k` | postprocess / pipeline | 3.0 | overall motion amplitude |
| `--sigma` | postprocess / pipeline | 1.1 | temporal smoothing of gained EMA |
| `REL` | `postprocess.py` | (vector) | per-articulator relative amplitude |
| `--no-smooth` | inversion / pipeline | off | skip savgol on raw EMA |

`K`/`REL` were tuned on one speaker; they're a sensible default for any speech
but aren't per-speaker calibrated, so amplitude may read a little strong/weak on
very different voices — adjust `-k` if so.
```
