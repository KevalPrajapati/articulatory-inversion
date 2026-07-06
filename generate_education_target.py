"""Generate a perfect, hand-authored target trajectory for "education".

The output is browser-friendly JSON, but the main payload mirrors the AAI PoC
shape: frames is a [T, 12] array with the standard EMA channel order.
"""

from __future__ import annotations

import json
from pathlib import Path


CHANNELS = [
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

FRAME_RATE = 60
DURATION = 3.60
SCREEN_ORIGIN_X = 520.0
SCREEN_ORIGIN_Y = 350.0
SCREEN_SCALE_X = 132.0
SCREEN_SCALE_Y = 82.0


def screen_to_ema(x: float, y: float) -> list[float]:
    """Convert authored SVG coordinates into normalized articulatory space."""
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
    # Idealized General American /ɛ dʒ ə k eɪ ʃ ə n/ target.
    raw = [
        {
            "t": 0.00,
            "dorsum": (306, 354),
            "body": (405, 337),
            "tip": (574, 327),
            "jaw": 5,
            "upper_lip": (684, 286),
            "lower_lip": (681, 334),
        },
        { # /ɛ/ (eh) - jaw slightly open, tongue mid-front
            "t": 0.40,
            "dorsum": (310, 330),
            "body": (440, 310),
            "tip": (570, 310),
            "jaw": 10,
            "upper_lip": (684, 280),
            "lower_lip": (680, 340),
        },
        { # /dʒ/ (j) - blade to palate, lips protruded
            "t": 0.80,
            "dorsum": (320, 330),
            "body": (460, 280),
            "tip": (590, 290),
            "jaw": 5,
            "upper_lip": (690, 275),
            "lower_lip": (685, 330),
        },
        { # /ə/ (uh) - relaxed
            "t": 1.10,
            "dorsum": (310, 340),
            "body": (420, 320),
            "tip": (570, 320),
            "jaw": 8,
            "upper_lip": (684, 283),
            "lower_lip": (681, 336),
        },
        { # /k/ - dorsum to velum
            "t": 1.40,
            "dorsum": (288, 236),
            "body": (356, 285),
            "tip": (493, 356),
            "jaw": 8,
            "upper_lip": (682, 285),
            "lower_lip": (679, 336),
        },
        { # /eɪ/ start (e)
            "t": 1.80,
            "dorsum": (310, 320),
            "body": (440, 300),
            "tip": (570, 300),
            "jaw": 10,
            "upper_lip": (684, 280),
            "lower_lip": (681, 336),
        },
        { # /eɪ/ end (ɪ)
            "t": 2.10,
            "dorsum": (310, 310),
            "body": (450, 280),
            "tip": (570, 290),
            "jaw": 6,
            "upper_lip": (684, 280),
            "lower_lip": (681, 336),
        },
        { # /ʃ/ (sh) - rounded lips, blade up
            "t": 2.50,
            "dorsum": (320, 320),
            "body": (450, 270),
            "tip": (580, 300),
            "jaw": 5,
            "upper_lip": (695, 275),
            "lower_lip": (690, 335),
        },
        { # /ə/ (uh) - relaxed
            "t": 2.80,
            "dorsum": (310, 340),
            "body": (420, 320),
            "tip": (570, 320),
            "jaw": 7,
            "upper_lip": (684, 283),
            "lower_lip": (681, 336),
        },
        { # /n/ - tip up, velum open
            "t": 3.10,
            "dorsum": (310, 340),
            "body": (440, 300),
            "tip": (620, 290),
            "jaw": 4,
            "upper_lip": (684, 283),
            "lower_lip": (681, 336),
        },
        {
            "t": 3.60,
            "dorsum": (306, 354),
            "body": (405, 337),
            "tip": (574, 327),
            "jaw": 5,
            "upper_lip": (684, 286),
            "lower_lip": (681, 334),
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
        "word": "education",
        "ipa": "/ɛ dʒ ə ˈk eɪ ʃ ə n/",
        "accent": "General American",
        "frameRate": FRAME_RATE,
        "duration": DURATION,
        "channels": CHANNELS,
        "frames": frames,
        "segments": [
            {
                "id": "ready",
                "label": "ready",
                "start": 0.00,
                "end": 0.20,
                "caption": "<strong>Ready</strong> The mouth starts relaxed.",
            },
            {
                "id": "eh",
                "label": "/ɛ/",
                "start": 0.20,
                "end": 0.60,
                "caption": "<strong>/ɛ/</strong> Short front vowel. Jaw slightly open.",
            },
            {
                "id": "j",
                "label": "/dʒ/",
                "start": 0.60,
                "end": 0.95,
                "caption": "<strong>/dʒ/</strong> Tongue blade touches the alveolar ridge. Lips somewhat protruded.",
            },
            {
                "id": "uh1",
                "label": "/ə/",
                "start": 0.95,
                "end": 1.25,
                "caption": "<strong>/ə/</strong> Quick relaxed schwa.",
            },
            {
                "id": "k",
                "label": "/k/",
                "start": 1.25,
                "end": 1.60,
                "caption": "<strong>/k/</strong> Tongue dorsum raises to seal against the soft palate.",
                "effects": {"velar": 1},
            },
            {
                "id": "ay",
                "label": "/eɪ/",
                "start": 1.60,
                "end": 2.30,
                "caption": "<strong>/eɪ/</strong> Diphthong. Tongue moves upward and forward.",
            },
            {
                "id": "sh",
                "label": "/ʃ/",
                "start": 2.30,
                "end": 2.65,
                "caption": "<strong>/ʃ/</strong> Lips round and protrude, tongue blade approaches the palate for friction.",
            },
            {
                "id": "uh2",
                "label": "/ə/",
                "start": 2.65,
                "end": 2.95,
                "caption": "<strong>/ə/</strong> Relaxed schwa.",
            },
            {
                "id": "n",
                "label": "/n/",
                "start": 2.95,
                "end": 3.30,
                "caption": "<strong>/n/</strong> Tongue tip to the alveolar ridge. Nasal resonance.",
                "effects": {"nasal": 1},
            },
            {
                "id": "done",
                "label": "done",
                "start": 3.30,
                "end": 3.60,
                "caption": "<strong>Done</strong> Word resolves.",
            },
        ],
        "phonemeTicks": [
            {"label": "/ɛ/", "time": 0.40},
            {"label": "/dʒ/", "time": 0.80},
            {"label": "/ə/", "time": 1.10},
            {"label": "/k/", "time": 1.40},
            {"label": "/eɪ/", "time": 1.95},
            {"label": "/ʃ/", "time": 2.50},
            {"label": "/ə/", "time": 2.80},
            {"label": "/n/", "time": 3.10},
        ],
        "notes": "Idealized target data for 'education'.",
    }

    out_path = Path("viewer/education_american_target.json")
    out_path.write_text(json.dumps(target, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} with {len(frames)} frames x {len(CHANNELS)} channels.")


if __name__ == "__main__":
    main()
