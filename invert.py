"""Acoustic-to-articulatory inversion wrapper built on SPARC.

The public contract is intentionally small: load a wav, run inversion, and
return a [T, 12] EMA trajectory matrix.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf


EMA_CHANNELS = [
    "tongue_dorsum_x",
    "tongue_dorsum_y",
    "tongue_body_x",
    "tongue_body_y",
    "tongue_tip_x",
    "tongue_tip_y",
    "lower_incisor_x",
    "lower_incisor_y",
    "upper_lip_x",
    "upper_lip_y",
    "lower_lip_x",
    "lower_lip_y",
]

EMA_ARTICULATORS = [
    "tongue_dorsum",
    "tongue_body",
    "tongue_tip",
    "lower_incisor",
    "upper_lip",
    "lower_lip",
]

DEFAULT_MODEL = os.environ.get("AAI_MODEL", "en")
DEFAULT_DEVICE = os.environ.get("AAI_DEVICE", "cpu")
DEFAULT_SAMPLE_RATE = 16000
MIN_INFERENCE_SECONDS = 1.0


def load_audio(path: str | Path, target_sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Return a mono float32 waveform at target_sr."""
    wav, sr = sf.read(str(path), always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32, copy=False)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)

    wav = wav - float(np.mean(wav))
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0:
        wav = wav / peak
    return wav.astype(np.float32, copy=False)


@lru_cache(maxsize=4)
def _load_sparc_model(model_name: str = DEFAULT_MODEL, device: str = DEFAULT_DEVICE):
    """Load SPARC lazily and skip synthesis-only submodules for this PoC."""
    from sparc import load_model

    return load_model(
        model_name,
        device=device,
        generator_ckpt=None,
        spk_ft_ckpt=None,
    )


def invert(
    wav: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    *,
    model_name: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    model: Optional[object] = None,
) -> np.ndarray:
    """
    Acoustic-to-articulatory inversion.

    Input: waveform [num_samples], float32, at sr.
    Output: EMA trajectories [T, 12], sampled at SPARC's feature rate, 50 Hz.
    """
    if sr != DEFAULT_SAMPLE_RATE:
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=DEFAULT_SAMPLE_RATE)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim != 1:
        raise ValueError(f"Expected mono waveform with shape [samples], got {wav.shape}")
    if wav.size == 0:
        raise ValueError("Cannot invert an empty waveform.")

    original_samples = wav.size
    min_samples = int(MIN_INFERENCE_SECONDS * DEFAULT_SAMPLE_RATE)
    if wav.size < min_samples:
        wav = np.pad(wav, (0, min_samples - wav.size))

    model = model or _load_sparc_model(model_name, device)
    outputs = model.inverter(wav, split_batch=True)
    ema = outputs[0]["ema"] if isinstance(outputs, list) else outputs["ema"]
    ema = np.asarray(ema, dtype=np.float32)
    if ema.ndim != 2 or ema.shape[1] != 12:
        raise RuntimeError(f"SPARC returned EMA with unexpected shape {ema.shape}; expected [T, 12].")

    target_frames = max(1, int(np.ceil(original_samples / (DEFAULT_SAMPLE_RATE / 50))))
    return ema[:target_frames]
