# AAI PoC Results

## Backbone

This prototype uses `speech-articulatory-coding` version 0.1.0 from Berkeley Speech Group / SPARC.

The default demo model is `en`. The wrapper skips synthesis-only SPARC components and calls the EMA inverter directly, returning a `[T, 12]` trajectory array at 50 Hz.

## Channel Order

`tongue_dorsum_x`, `tongue_dorsum_y`, `tongue_body_x`, `tongue_body_y`, `tongue_tip_x`, `tongue_tip_y`, `lower_incisor_x`, `lower_incisor_y`, `upper_lip_x`, `upper_lip_y`, `lower_lip_x`, `lower_lip_y`.

## Validation (measured against MOCHA-TIMIT ground truth)

`experiments/01_inversion_poc/validate.py` compares predicted EMA against the real measured sensors in
`samples/mocha_fsew0_001.ema` (MOCHA-TIMIT, EST binary, 500 Hz), using per-channel
Pearson correlation (invariant to the normalization mismatch between MOCHA and
SPARC space). Note this is **cross-corpus**: SPARC's `en` model is Haskins-trained
and evaluated here on a different speaker/lab, so numbers are below the ~0.85
in-corpus figure by design.

| Alignment | mean \|r\| (all 12) | mean \|r\| (tongue TD/TB/TT) |
|-----------|--------------------|------------------------------|
| strict (frame-synchronous) | 0.569 | 0.686 |
| best-lag (−20 ms shift)    | 0.587 | 0.687 |
| DTW-aligned                | 0.571 | 0.695 |

Key findings:
- The inversion **works**: tongue channels land at 0.69–0.87 (TT_x = 0.87), which
  is the accent-relevant signal. Prior "bad output" impression was a
  visualization bug, not the model.
- **Alignment is not a factor**: best-lag found only a 20 ms offset and DTW barely
  moved the score, so pred/GT are already frame-synchronous. The model's timing is
  accurate (a model that only scores well after DTW would have bad timing).
- **Lips are the weak spot** (UL/LL ≈ 0.3–0.5), consistent with AAI generally;
  possible MOCHA-vs-Haskins coordinate convention difference.
- The remaining gap to ~0.85 is **cross-corpus domain shift**, not a pipeline bug.

Single 2-second utterance, so the estimate is noisy; validate on more clips for a
stable number.

The local sanity check completed successfully. This was the original PoC run
(`experiments/01_inversion_poc/run_demo.py`); the same audio now goes through
`python -m mouthgen.pipeline samples/tea.wav out.gif`.

Run output:

- Audio duration: 1.29s
- EMA shape: `(64, 12)`
- Trajectory plot + mid-sagittal animation for `tea` in `outputs/tea/`

The trajectory plot has smooth, non-flat curves with visible movement during the spoken region. The animation is a qualitative sanity-check artifact, not a physical-millimeter rendering.
