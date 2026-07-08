"""Generate a perfect, hand-authored target trajectory for "think".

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
DURATION = 3.10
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
    # These points are an idealized General American /theta ih ng k/ target.
    # They are authored in the same sagittal drawing space as the viewer, then
    # converted to normalized EMA-like coordinates for data interchange.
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
        {
            "t": 0.38,
            "dorsum": (326, 357),
            "body": (455, 335),
            "tip": (650, 307),
            "jaw": 15,
            "upper_lip": (687, 283),
            "lower_lip": (685, 344),
        },
        {
            "t": 0.92,
            "dorsum": (327, 355),
            "body": (456, 334),
            "tip": (647, 309),
            "jaw": 14,
            "upper_lip": (687, 283),
            "lower_lip": (684, 343),
        },
        {
            "t": 1.22,
            "dorsum": (322, 316),
            "body": (424, 302),
            "tip": (556, 329),
            "jaw": 10,
            "upper_lip": (684, 283),
            "lower_lip": (681, 337),
        },
        {
            "t": 1.62,
            "dorsum": (314, 312),
            "body": (404, 300),
            "tip": (536, 336),
            "jaw": 8,
            "upper_lip": (682, 283),
            "lower_lip": (679, 335),
        },
        {
            "t": 2.02,
            "dorsum": (288, 236),
            "body": (356, 285),
            "tip": (493, 356),
            "jaw": 5,
            "upper_lip": (681, 284),
            "lower_lip": (678, 332),
        },
        {
            "t": 2.38,
            "dorsum": (286, 232),
            "body": (350, 284),
            "tip": (488, 360),
            "jaw": 4,
            "upper_lip": (681, 284),
            "lower_lip": (677, 332),
        },
        {
            "t": 2.66,
            "dorsum": (304, 278),
            "body": (366, 306),
            "tip": (506, 352),
            "jaw": 8,
            "upper_lip": (682, 285),
            "lower_lip": (679, 336),
        },
        {
            "t": 3.10,
            "dorsum": (315, 340),
            "body": (405, 326),
            "tip": (552, 333),
            "jaw": 3,
            "upper_lip": (683, 286),
            "lower_lip": (680, 334),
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
        "word": "think",
        "ipa": "/θɪŋk/",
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
                "end": 0.30,
                "caption": "<strong>Ready</strong> The mouth starts relaxed before the word begins.",
            },
            {
                "id": "theta",
                "label": "/θ/",
                "start": 0.30,
                "end": 1.02,
                "caption": "<strong>/θ/</strong> Tongue tip lightly between the teeth, with a narrow voiceless airflow channel.",
                "effects": {"airflow": 1, "theta": 1},
            },
            {
                "id": "ih",
                "label": "/ɪ/",
                "start": 1.02,
                "end": 1.72,
                "caption": "<strong>/ɪ/</strong> Short lax vowel. The tongue retracts and sits high-mid, with relaxed lips.",
            },
            {
                "id": "ng",
                "label": "/ŋ/",
                "start": 1.72,
                "end": 2.22,
                "caption": "<strong>/ŋ/</strong> The tongue back seals against the soft palate while air resonates through the nose.",
                "effects": {"nasal": 1, "velar": 1},
            },
            {
                "id": "k_closure",
                "label": "/k/",
                "start": 2.22,
                "end": 2.52,
                "caption": "<strong>/k/ closure</strong> The same back-of-tongue contact becomes a brief stop closure.",
                "effects": {"velar": 1},
            },
            {
                "id": "k_release",
                "label": "/k/",
                "start": 2.52,
                "end": 2.78,
                "caption": "<strong>/k/ release</strong> The back of the tongue drops away, creating the final release of \"think.\"",
                "effects": {"burst": 1, "velar": 0.2},
            },
            {
                "id": "done",
                "label": "done",
                "start": 2.78,
                "end": 3.10,
                "caption": "<strong>Done</strong> The word resolves after the final /k/ release.",
            },
        ],
        "phonemeTicks": [
            {"label": "/θ/", "time": 0.52},
            {"label": "/ɪ/", "time": 1.32},
            {"label": "/ŋ/", "time": 2.02},
            {"label": "/k/", "time": 2.55},
        ],
        "notes": "Idealized target data, authored for visualization. Values are normalized EMA-like coordinates, not measured millimeters.",
    }

    out_path = Path("viewer/think_american_target.json")
    out_path.write_text(json.dumps(target, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} with {len(frames)} frames x {len(CHANNELS)} channels.")


if __name__ == "__main__":
    main()
