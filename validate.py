"""Validate SPARC acoustic-to-articulatory inversion against measured EMA.

Ground truth here is MOCHA-TIMIT (EST binary track, 500 Hz). We compare the
predicted [T,12] EMA against the real sensor trajectories with Pearson
correlation per channel, which is invariant to the per-channel scale/offset
difference between MOCHA and SPARC's normalized output space.

Three alignment regimes are reported:
  1. strict     - frame-synchronous, truncated to the overlap. The honest
                  AAI metric: the model must get timing right too.
  2. best-lag   - allow a small constant global shift (fixes pipeline offset).
  3. dtw        - dynamic time warping (upper bound; also the alignment reused
                  for learner-vs-native side-by-side comparison).
"""

from __future__ import annotations

import re
from pathlib import Path

import librosa
import numpy as np

from invert import load_audio, invert

# MOCHA .ema stores per-articulator (x, y). We reorder into SPARC's channel
# order: tongue dorsum, tongue body/blade, tongue tip, lower incisor (jaw),
# upper lip, lower lip -- each as (x, y).
MOCHA_TO_SPARC = [
    ("td_x", "td_y"),  # tongue dorsum
    ("tb_x", "tb_y"),  # tongue body / blade
    ("tt_x", "tt_y"),  # tongue tip
    ("li_x", "li_y"),  # lower incisor (jaw)
    ("ul_x", "ul_y"),  # upper lip
    ("ll_x", "ll_y"),  # lower lip
]
LABELS = [
    "TD_x", "TD_y", "TB_x", "TB_y", "TT_x", "TT_y",
    "JAW_x", "JAW_y", "UL_x", "UL_y", "LL_x", "LL_y",
]
MOCHA_SR = 500.0
SPARC_SR = 50.0


def load_mocha_ema(path: str | Path) -> np.ndarray:
    """Parse a MOCHA-TIMIT EST binary .ema file into [T, 12] in SPARC order."""
    raw = Path(path).read_bytes()
    marker = b"EST_Header_End\n"
    split = raw.find(marker)
    header = raw[:split].decode("latin1")
    data = raw[split + len(marker):]

    num_frames = int(re.search(r"NumFrames (\d+)", header).group(1))
    num_channels = int(re.search(r"NumChannels (\d+)", header).group(1))
    names = {int(m.group(1)): m.group(2) for m in re.finditer(r"Channel_(\d+) (\S+)", header)}
    index = {name: i for i, name in names.items()}

    # Each frame is [time, break, ch0..ch(n-1)] little-endian float32.
    frames = np.frombuffer(data, dtype="<f4").reshape(num_frames, 2 + num_channels)
    channels = frames[:, 2:]

    cols = []
    for x_name, y_name in MOCHA_TO_SPARC:
        cols.append(channels[:, index[x_name]])
        cols.append(channels[:, index[y_name]])
    return np.stack(cols, axis=1)


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def pearson_per_channel(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Signed Pearson r for each of the 12 channels over paired frames."""
    out = np.zeros(pred.shape[1])
    for k in range(pred.shape[1]):
        a = pred[:, k] - pred[:, k].mean()
        b = truth[:, k] - truth[:, k].mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        out[k] = float(a @ b / denom) if denom > 0 else 0.0
    return out


def best_lag(pred: np.ndarray, truth: np.ndarray, max_lag: int = 15):
    """Find the integer global shift maximizing mean |r| over the tongue+jaw."""
    tongue = slice(0, 8)  # TD, TB, TT, JAW -- the reliable channels
    best = (0, -np.inf)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            p, t = pred[lag:], truth[: len(truth) - lag]
        else:
            p, t = pred[: len(pred) + lag], truth[-lag:]
        n = min(len(p), len(t))
        if n < 20:
            continue
        score = np.mean(np.abs(pearson_per_channel(p[:n, tongue], t[:n, tongue])))
        if score > best[1]:
            best = (lag, score)
    lag = best[0]
    if lag >= 0:
        p, t = pred[lag:], truth[: len(truth) - lag]
    else:
        p, t = pred[: len(pred) + lag], truth[-lag:]
    n = min(len(p), len(t))
    return p[:n], t[:n], lag


def dtw_align(pred: np.ndarray, truth: np.ndarray):
    """DTW-align on z-scored tongue+jaw, apply the warp path to all channels."""
    tongue = slice(0, 8)
    feat_p = _zscore(pred[:, tongue]).T   # [feat, T_pred]
    feat_t = _zscore(truth[:, tongue]).T  # [feat, T_truth]
    _, wp = librosa.sequence.dtw(X=feat_p, Y=feat_t, metric="euclidean")
    wp = wp[::-1]  # librosa returns the path in reverse
    p_idx, t_idx = wp[:, 0], wp[:, 1]
    return pred[p_idx], truth[t_idx]


def _report(name: str, pred: np.ndarray, truth: np.ndarray) -> float:
    cors = pearson_per_channel(pred, truth)
    mean_abs = float(np.mean(np.abs(cors)))
    tongue_mean = float(np.mean(np.abs(cors[0:6])))  # TD, TB, TT
    print(f"\n=== {name}  ({len(pred)} paired frames) ===")
    for k in range(12):
        print(f"  {LABELS[k]:7s}  {cors[k]:+.3f}")
    print(f"  mean |r| (all 12):        {mean_abs:.3f}")
    print(f"  mean |r| (tongue TD/TB/TT):{tongue_mean:.3f}")
    return mean_abs


def main(wav="samples/mocha_fsew0_001.wav", ema="samples/mocha_fsew0_001.ema"):
    gt = load_mocha_ema(ema)
    gt50 = librosa.resample(gt.T.astype("float32"), orig_sr=MOCHA_SR, target_sr=SPARC_SR).T
    pred = invert(load_audio(wav))
    print(f"pred {pred.shape} ({len(pred)/SPARC_SR:.2f}s)   gt->50Hz {gt50.shape} ({len(gt50)/SPARC_SR:.2f}s)")

    n = min(len(pred), len(gt50))
    _report("strict (frame-synchronous)", pred[:n], gt50[:n])

    p_lag, t_lag, lag = best_lag(pred, gt50)
    _report(f"best-lag (shift={lag} frames = {lag*1000/SPARC_SR:.0f} ms)", p_lag, t_lag)

    p_dtw, t_dtw = dtw_align(pred, gt50)
    _report("DTW-aligned", p_dtw, t_dtw)


if __name__ == "__main__":
    main()
