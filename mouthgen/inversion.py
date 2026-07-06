"""Stage 1 — audio -> SPARC articulatory EMA.

Loads any audio (wav/mp3/flac/...) via librosa, mono-mixes and resamples to the
model rate, runs SPARC's acoustic-to-articulatory inversion, applies Savitzky-
Golay smoothing, and returns a (T, 12) EMA array + frame rate.

Run standalone:
    python -m mouthgen.inversion audio.wav ema.npz          # -> npz artifact
    python -m mouthgen.inversion audio.wav ema.csv --csv    # -> csv (human view)
"""
import numpy as np
from scipy.signal import savgol_filter

from .io_utils import EMA_NAMES, save_ema, save_ema_csv

_MODEL = None


def _get_model():
    """Lazily load the inversion-only SPARC model on CPU (cached)."""
    global _MODEL
    if _MODEL is None:
        from sparc import load_model
        _MODEL = load_model("feature_extraction", device="cpu")
    return _MODEL


def invert(audio_path, smooth=True, model=None):
    """audio file -> (ema (T,12) float64, fps float).

    Resampling/mono handled here so any input format/rate works.
    """
    import librosa
    model = model or _get_model()
    sr = getattr(model, "sr", 16000)
    wav, _ = librosa.load(audio_path, sr=sr, mono=True)      # float32 mono @ model rate
    dur = len(wav) / sr

    out = model.encode(wav.astype(np.float64))
    ema = out["ema"].astype(np.float64)                      # (T, 12)
    fps = len(ema) / dur if dur > 0 else 49.7

    if smooth and len(ema) >= 7:
        win = 7
        for c in range(ema.shape[1]):
            ema[:, c] = savgol_filter(ema[:, c], window_length=win, polyorder=3)

    assert not np.isnan(ema).any(), "inversion produced NaNs"
    return ema, fps


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="audio -> SPARC EMA")
    ap.add_argument("audio")
    ap.add_argument("out", help="output .npz (or .csv with --csv)")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--csv", action="store_true", help="write CSV instead of npz")
    a = ap.parse_args()
    ema, fps = invert(a.audio, smooth=not a.no_smooth)
    if a.csv:
        save_ema_csv(a.out, ema, EMA_NAMES)
    else:
        save_ema(a.out, ema, fps, EMA_NAMES)
    print(f"wrote {a.out}  ({len(ema)} frames @ {fps:.2f} Hz)")


if __name__ == "__main__":
    _cli()
