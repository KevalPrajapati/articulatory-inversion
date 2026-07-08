# 02 — midsagittal renderer

**Question:** can the 12-channel EMA be drawn as a side-view mouth that
*reads as speech* to a human eye?

**Answer:** eventually — after two findings that now live in
`mouthgen/postprocess.py` and `mouthgen/render.py`:

1. **Template-anchored layout.** Raw SPARC coordinates aren't anatomical
   pixels; `visualize.ema_to_layout` anchors each articulator to a template
   pose and applies scaled displacements, keeping anatomy sane (upper lip above
   lower lip above jaw).
2. **Per-channel gain.** A single global gain made every articulator flail with
   equal amplitude — the "everything flailing" bug. The fix is a per-channel
   gain vector (`K * REL`) restoring the natural amplitude hierarchy: tongue
   tip and jaw move a lot, upper lip barely. `outputs/gain_compare.gif` shows
   before/after.

Files:
- `visualize.py` — trajectory plots + `ema_to_layout` + matplotlib animation
- `render_midsagittal.py` — the dedicated 2D renderer this phase converged on
- `midsagittal.html` — early in-browser canvas version
- `ema_smoothed.npy` — smoothing-stage intermediate

Diagnostic GIFs/montages from this phase are in `outputs/diagnostics/`.
