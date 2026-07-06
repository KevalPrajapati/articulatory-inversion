"""Generate a perfect, hand-authored target trajectory for "a perfect education"."""
from __future__ import annotations
import json
from pathlib import Path

CHANNELS = [
    "tongue_dorsum_x", "tongue_dorsum_y",
    "tongue_body_x", "tongue_body_y",
    "tongue_tip_x", "tongue_tip_y",
    "lower_incisor_x", "lower_incisor_y",
    "upper_lip_x", "upper_lip_y",
    "lower_lip_x", "lower_lip_y",
]

FRAME_RATE = 60
DURATION = 5.60
SCREEN_ORIGIN_X = 520.0
SCREEN_ORIGIN_Y = 350.0
SCREEN_SCALE_X = 132.0
SCREEN_SCALE_Y = 82.0

def screen_to_ema(x: float, y: float) -> list[float]:
    return [
        round((x - SCREEN_ORIGIN_X) / SCREEN_SCALE_X, 6),
        round((SCREEN_ORIGIN_Y - y) / SCREEN_SCALE_Y, 6),
    ]

def smoothstep(v: float) -> float:
    return v * v * (3.0 - 2.0 * v)

def mix(a: float, b: float, f: float) -> float:
    return a + (b - a) * f

def mix_frame(a: dict, b: dict, f: float) -> list[float]:
    values: list[float] = []
    for key in ["dorsum", "body", "tip", "lower_incisor", "upper_lip", "lower_lip"]:
        ax, ay = a[key]
        bx, by = b[key]
        values.extend([round(mix(ax, bx, f), 6), round(mix(ay, by, f), 6)])
    return values

def make_keyframes() -> list[dict]:
    raw = [
        {
            "t": 0.00,
            "dorsum": (306, 354), "body": (405, 337), "tip": (574, 327),
            "jaw": 5, "upper_lip": (684, 286), "lower_lip": (681, 334),
        },
        { # /ə/ (a)
            "t": 0.30,
            "dorsum": (310, 340), "body": (420, 320), "tip": (570, 320),
            "jaw": 8, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /p/ (p - lips touch)
            "t": 0.60,
            "dorsum": (310, 340), "body": (420, 320), "tip": (570, 320),
            "jaw": 2, "upper_lip": (684, 300), "lower_lip": (681, 325),
        },
        { # /ɜr/ (er - lips slightly rounded, tongue bunched back)
            "t": 0.90,
            "dorsum": (290, 310), "body": (400, 280), "tip": (540, 300),
            "jaw": 8, "upper_lip": (684, 285), "lower_lip": (681, 330),
        },
        { # /f/ (f - lower lip to upper teeth)
            "t": 1.20,
            "dorsum": (290, 310), "body": (400, 280), "tip": (540, 300),
            "jaw": 4, "upper_lip": (684, 283), "lower_lip": (655, 305),
        },
        { # /ɪ/ (i)
            "t": 1.50,
            "dorsum": (310, 320), "body": (440, 300), "tip": (570, 300),
            "jaw": 6, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /k/
            "t": 1.80,
            "dorsum": (288, 236), "body": (356, 285), "tip": (493, 356),
            "jaw": 6, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /t/ (tip to alveolar)
            "t": 2.10,
            "dorsum": (310, 340), "body": (440, 310), "tip": (620, 290),
            "jaw": 4, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /ɛ/ (education)
            "t": 2.40,
            "dorsum": (310, 330), "body": (440, 310), "tip": (570, 310),
            "jaw": 10, "upper_lip": (684, 280), "lower_lip": (680, 340),
        },
        { # /dʒ/
            "t": 2.80,
            "dorsum": (320, 330), "body": (460, 280), "tip": (590, 290),
            "jaw": 5, "upper_lip": (690, 275), "lower_lip": (685, 330),
        },
        { # /ə/
            "t": 3.10,
            "dorsum": (310, 340), "body": (420, 320), "tip": (570, 320),
            "jaw": 8, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /k/
            "t": 3.40,
            "dorsum": (288, 236), "body": (356, 285), "tip": (493, 356),
            "jaw": 8, "upper_lip": (682, 285), "lower_lip": (679, 336),
        },
        { # /eɪ/ start
            "t": 3.80,
            "dorsum": (310, 320), "body": (440, 300), "tip": (570, 300),
            "jaw": 10, "upper_lip": (684, 280), "lower_lip": (681, 336),
        },
        { # /eɪ/ end
            "t": 4.10,
            "dorsum": (310, 310), "body": (450, 280), "tip": (570, 290),
            "jaw": 6, "upper_lip": (684, 280), "lower_lip": (681, 336),
        },
        { # /ʃ/
            "t": 4.50,
            "dorsum": (320, 320), "body": (450, 270), "tip": (580, 300),
            "jaw": 5, "upper_lip": (695, 275), "lower_lip": (690, 335),
        },
        { # /ə/
            "t": 4.80,
            "dorsum": (310, 340), "body": (420, 320), "tip": (570, 320),
            "jaw": 7, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # /n/
            "t": 5.10,
            "dorsum": (310, 340), "body": (440, 300), "tip": (620, 290),
            "jaw": 4, "upper_lip": (684, 283), "lower_lip": (681, 336),
        },
        { # done
            "t": 5.60,
            "dorsum": (306, 354), "body": (405, 337), "tip": (574, 327),
            "jaw": 5, "upper_lip": (684, 286), "lower_lip": (681, 334),
        },
    ]

    keyframes = []
    for item in raw:
        jaw = item["jaw"]
        lower_incisor = (624, 330 + jaw)
        converted = {
            "t": item["t"],
            "dorsum": screen_to_ema(*item["dorsum"]),
            "body": screen_to_ema(*item["body"]),
            "tip": screen_to_ema(*item["tip"]),
            "lower_incisor": screen_to_ema(*lower_incisor),
            "upper_lip": screen_to_ema(*item["upper_lip"]),
            "lower_lip": screen_to_ema(*item["lower_lip"]),
        }
        keyframes.append(converted)
    return keyframes

def sample_frame(t: float, keyframes: list[dict]) -> list[float]:
    for i in range(len(keyframes) - 1):
        a = keyframes[i]
        b = keyframes[i + 1]
        if a["t"] <= t <= b["t"]:
            f = smoothstep((t - a["t"]) / (b["t"] - a["t"]))
            return mix_frame(a, b, f)
    return mix_frame(keyframes[-1], keyframes[-1], 0.0)

def main() -> None:
    keyframes = make_keyframes()
    total_frames = int(round(DURATION * FRAME_RATE)) + 1
    frames = [sample_frame(i / FRAME_RATE, keyframes) for i in range(total_frames)]
    target = {
        "version": 1,
        "word": "a perfect education",
        "ipa": "/ə ˈp ɜr f ɪ k t ɛ dʒ ə ˈk eɪ ʃ ə n/",
        "accent": "General American",
        "frameRate": FRAME_RATE,
        "duration": DURATION,
        "channels": CHANNELS,
        "frames": frames,
        "segments": [
            { "id": "ready", "label": "ready", "start": 0.00, "end": 0.15, "caption": "Ready" },
            { "id": "a", "label": "/ə/", "start": 0.15, "end": 0.45, "caption": "/ə/" },
            { "id": "p", "label": "/p/", "start": 0.45, "end": 0.75, "caption": "/p/ - lips touch" },
            { "id": "er", "label": "/ɜr/", "start": 0.75, "end": 1.05, "caption": "/ɜr/" },
            { "id": "f", "label": "/f/", "start": 1.05, "end": 1.35, "caption": "/f/" },
            { "id": "i", "label": "/ɪ/", "start": 1.35, "end": 1.65, "caption": "/ɪ/" },
            { "id": "k1", "label": "/k/", "start": 1.65, "end": 1.95, "caption": "/k/" },
            { "id": "t", "label": "/t/", "start": 1.95, "end": 2.25, "caption": "/t/" },
            { "id": "eh", "label": "/ɛ/", "start": 2.25, "end": 2.60, "caption": "/ɛ/" },
            { "id": "j", "label": "/dʒ/", "start": 2.60, "end": 2.95, "caption": "/dʒ/" },
            { "id": "uh1", "label": "/ə/", "start": 2.95, "end": 3.25, "caption": "/ə/" },
            { "id": "k2", "label": "/k/", "start": 3.25, "end": 3.60, "caption": "/k/" },
            { "id": "ay", "label": "/eɪ/", "start": 3.60, "end": 4.30, "caption": "/eɪ/" },
            { "id": "sh", "label": "/ʃ/", "start": 4.30, "end": 4.65, "caption": "/ʃ/" },
            { "id": "uh2", "label": "/ə/", "start": 4.65, "end": 4.95, "caption": "/ə/" },
            { "id": "n", "label": "/n/", "start": 4.95, "end": 5.30, "caption": "/n/" },
            { "id": "done", "label": "done", "start": 5.30, "end": 5.60, "caption": "Done" },
        ],
        "phonemeTicks": [
            {"label": "/p/", "time": 0.60},
            {"label": "/f/", "time": 1.20},
            {"label": "/t/", "time": 2.10},
            {"label": "/ɛ/", "time": 2.40},
        ],
        "notes": "Idealized target data for 'a perfect education'.",
    }

    out_path = Path("viewer/a_perfect_education_target.json")
    out_path.write_text(json.dumps(target, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} with {len(frames)} frames x {len(CHANNELS)} channels.")

if __name__ == "__main__":
    main()
