# SPARC Web Demo — acoustic-to-articulatory inversion

A browser demo that visualizes SPARC inversion as a clean 2D mid-sagittal
animation: a **filled smooth tongue** inside a vocal-tract outline, synced to
audio. Styled after the Berkeley SPARC demo.

## Pipeline reuse (important)

This demo does **not** reimplement the model. `generate_data.py` imports and
calls the exact validated functions from the research repo:

- `invert.invert()` — acoustic waveform → `[T, 12]` EMA @ 50 Hz
- `visualize.ema_to_layout()` — EMA → anatomically-anchored `(T, 6, 2)` coords

It also exports the **same** backdrop control points that `visualize.py` draws
(`ANATOMICAL_ANCHORS`, `_BACKDROP_CURVES`, `_ALVEOLAR_RIDGE`, head profile, lip
rest), so the browser draws the same vocal tract the matplotlib view does.

## Regenerate data

From the repo root, with the project venv active (repo root must be importable):

```bash
source venv/bin/activate
PYTHONPATH="$(git rev-parse --show-toplevel)" python sparc-web-demo/generate_data.py
```

Writes, per clip, into `data/<clip>/`:
- `ema.npy` — raw `[T, 12]` float32 EMA @ 50 Hz (straight from `invert()`)
- `layout.json` — `ema_to_layout()` coords + backdrop geometry + metadata
- `audio.wav` — source wav (16 kHz mono) for playback

Clips: `tea`, `education`, `perfect_education`.

## Run the demo

```bash
cd sparc-web-demo && python3 -m http.server 8777
# open http://localhost:8777/
```

## Structure

- `index.html` — page shell + clip picker
- `src/dataSource.js` — `StoredClipSource` (loads `layout.json`). A
  `LiveInversionSource` placeholder marks where live capture (record → local
  `invert()` endpoint → `ema_to_layout` → same interface) plugs in later.
- `src/scene.js` — coordinate transform + backdrop, filled tongue, lips, jaw
- `src/geom.js` — Catmull-Rom → Bezier smooth-spline helpers
- `src/app.js` — bootstrap / render loop / controls

## Live-ready

The renderer consumes only `{ numFrames, frameRate, layoutAt(i), backdrop, ... }`.
A live source implementing that interface can replace the stored clips with no
renderer changes. The backend is intentionally **not** built in this pass.
