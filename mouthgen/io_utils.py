"""Small load/save helpers for the artifacts passed between pipeline stages.

Two intermediate artifact types, both .npz so they carry metadata:
  * EMA   artifact: keys `ema` (T,12) float32, `names` (12,) str, `fps` float
  * POSES artifact: keys `poses` (T,7) float32, `param_names` (7,) str,
                    `fps` float, `caption` str
"""
import numpy as np

EMA_NAMES = ["TD_x", "TD_y", "TB_x", "TB_y", "TT_x", "TT_y",
             "LI_x", "LI_y", "UL_x", "UL_y", "LL_x", "LL_y"]
POSE_PARAMS = ["jaw", "tipx", "tipy", "dors", "body", "blade", "gap"]


def save_ema(path, ema, fps, names=EMA_NAMES):
    np.savez(path, ema=np.asarray(ema, np.float32),
             names=np.array(names), fps=float(fps))


def load_ema(path):
    d = np.load(path, allow_pickle=True)
    return d["ema"].astype(np.float64), [str(n) for n in d["names"]], float(d["fps"])


def save_ema_csv(path, ema, names=EMA_NAMES):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for row in np.asarray(ema):
            w.writerow([f"{v:.6f}" for v in row])


def load_ema_csv(path):
    import csv
    rows = list(csv.reader(open(path)))
    names = rows[0]
    ema = np.array([[float(x) for x in r] for r in rows[1:]], float)
    return ema, names


def save_poses(path, poses, fps, caption="", param_names=POSE_PARAMS):
    np.savez(path, poses=np.asarray(poses, np.float32),
             param_names=np.array(param_names), fps=float(fps),
             caption=str(caption))


def load_poses(path):
    d = np.load(path, allow_pickle=True)
    return (d["poses"].astype(np.float64), [str(n) for n in d["param_names"]],
            float(d["fps"]), str(d["caption"]))
