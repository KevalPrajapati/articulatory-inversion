# 04 — viewers and players

**Question:** what's the right way to *look at* this data — static GIFs, a 3D
scene, or an interactive player?

**Answer:** iterated through several: matplotlib GIFs → a Three.js viewer
(`viewer/`, served by `serve_viewer.py`) → a self-contained canvas player with
scrub/speed controls (`build_player.py` → `generation_player.html`) → a
web-component demo (`sparc-web-demo/`). All of these are **superseded by
`webapp/`**, which does live recording + audio-synced playback against the
`mouthgen` pipeline. Kept because the JSON export formats and the canvas
drawing code document how the layout/pose conventions evolved.

Files:
- `viewer/` — Three.js EMA viewer + per-utterance target JSONs and players
- `sparc-web-demo/` — standalone web demo with bundled data
- `build_player.py`, `generation_player.html` — self-contained scrubber player
- `serve_viewer.py` — local HTTP server (file:// blocks fetch)
- `export_viewer_data.py`, `export_education_npy.py`,
  `wrap_model_data_for_viewer.py` — npy ↔ viewer-JSON converters
