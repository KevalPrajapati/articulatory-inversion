"""Canonical ("target") articulation from a phoneme track.

The webapp shows two mouths side by side:
  * "You"    — real articulation from SPARC inversion of the user's audio.
  * "Target" — the canonical/textbook articulation of the SAME words, built here
               from the phoneme sequence + alignment timing.

This is deliberately model-driven (it's a reference target, not the user's
audio): each phoneme maps to a canonical articulatory pose, and we keyframe-
interpolate between phoneme onsets (smoothstep) on the same frame clock as the
real animation, so the two play in lock-step.

Poses are in the player format used by ema_to_player_poses / the canvas:
  jaw, tipx, tipy, dors, body, blade, ul_dy, ll_dy, ul_dx, ll_dx
"""

# neutral rest pose (matches the canvas REST)
REST = dict(jaw=0.28, tipx=71, tipy=49, dors=49, body=47, blade=47,
            ul_dy=0.0, ll_dy=0.0, ul_dx=0.0, ll_dx=0.0)

# Per-phoneme canonical targets as partial overrides on REST.
# Lips: ll_dy≈+6 closes the mouth (draw's lower-lip baseline is uly-6); positive
# ul_dx/ll_dx protrude/round the lips; tipy high + tipx forward = tongue-tip to
# ridge; high dors = tongue-dorsum to soft palate.
CANON = {
    # --- bilabial: full lip seal ---
    "P": dict(jaw=0.12, ll_dy=6.0, ul_dy=-0.5),
    "B": dict(jaw=0.12, ll_dy=6.0, ul_dy=-0.5),
    "M": dict(jaw=0.13, ll_dy=6.0, ul_dy=-0.5),
    # --- labiodental: lower lip to upper teeth ---
    "F": dict(jaw=0.16, ll_dy=3.6, ul_dy=0.2),
    "V": dict(jaw=0.16, ll_dy=3.6, ul_dy=0.2),
    # --- dental: tongue tip forward to teeth ---
    "TH": dict(jaw=0.20, tipx=74, tipy=53),
    "DH": dict(jaw=0.20, tipx=74, tipy=53),
    # --- alveolar stop/nasal: tip to ridge ---
    "T": dict(jaw=0.20, tipx=73, tipy=56),
    "D": dict(jaw=0.20, tipx=73, tipy=56),
    "N": dict(jaw=0.22, tipx=73, tipy=56),
    # --- alveolar sibilant: tip near ridge (grooved) ---
    "S": dict(jaw=0.17, tipx=73, tipy=54),
    "Z": dict(jaw=0.17, tipx=73, tipy=54),
    # --- postalveolar: slight tip lower + lip protrusion ---
    "SH": dict(jaw=0.20, tipx=70, tipy=53, ul_dx=1.0, ll_dx=1.0),
    "ZH": dict(jaw=0.20, tipx=70, tipy=53, ul_dx=1.0, ll_dx=1.0),
    "CH": dict(jaw=0.18, tipx=72, tipy=55, ul_dx=0.8, ll_dx=0.8),
    "JH": dict(jaw=0.18, tipx=72, tipy=55, ul_dx=0.8, ll_dx=0.8),
    # --- velar: dorsum to soft palate ---
    "K": dict(jaw=0.28, dors=61, body=51),
    "G": dict(jaw=0.28, dors=61, body=51),
    "NG": dict(jaw=0.28, dors=61, body=51),
    # --- approximants ---
    "R": dict(jaw=0.30, tipx=68, tipy=50, body=50, ul_dx=0.6, ll_dx=0.6),  # bunched rhotic
    "L": dict(jaw=0.25, tipx=73, tipy=55),                                  # tip lateral
    "W": dict(jaw=0.22, dors=52, ul_dx=1.6, ll_dx=1.6),                     # round + back
    "Y": dict(jaw=0.22, dors=52, body=52, blade=52),                       # high front glide
    "HH": dict(jaw=0.35),                                                   # open glottal
    # --- vowels (height ~ jaw/tongue, backness, rounding) ---
    "IY": dict(jaw=0.22, dors=52, body=52, blade=52),   # high front
    "IH": dict(jaw=0.28, dors=50, body=50, blade=50),   # near-high front
    "EH": dict(jaw=0.40, body=47),                      # mid front
    "AE": dict(jaw=0.55, tipx=70, body=45),             # low front
    "AH": dict(jaw=0.35),                               # mid central
    "ER": dict(jaw=0.33, tipx=68, body=49, ul_dx=0.5, ll_dx=0.5),  # rhotic mid
    "AA": dict(jaw=0.60, dors=45, body=44),             # low back
    "AO": dict(jaw=0.50, ul_dx=1.0, ll_dx=1.0),         # low-mid back round
    "UH": dict(jaw=0.30, dors=52, ul_dx=1.0, ll_dx=1.0),  # near-high back round
    "UW": dict(jaw=0.24, dors=53, body=52, ul_dx=1.6, ll_dx=1.6),  # high back round
    # --- diphthongs: representative mid target ---
    "AY": dict(jaw=0.45),
    "EY": dict(jaw=0.38, body=48),
    "OW": dict(jaw=0.38, ul_dx=1.0, ll_dx=1.0),
    "AW": dict(jaw=0.48, ul_dx=0.8, ll_dx=0.8),
    "OY": dict(jaw=0.42, ul_dx=0.8, ll_dx=0.8),
}

_CLIP = dict(jaw=(0.02, 1.0), tipx=(62, 74), tipy=(40, 58), dors=(40, 64),
             body=(40, 58), blade=(40, 58), ul_dy=(-4, 5), ll_dy=(-6, 6),
             ul_dx=(-2, 2), ll_dx=(-3, 3))
_KEYS = list(REST.keys())


def _target(arpabet):
    t = dict(REST)
    t.update(CANON.get(arpabet, {}))
    return t


def _ss(a, b, u):
    u = 0.0 if u < 0 else (1.0 if u > 1 else u)
    return a + (b - a) * (u * u * (3 - 2 * u))


def canonical_poses(phon, n, round_to=3):
    """Phoneme track -> list of n canonical player-pose dicts.

    `phon` = [{"frame", "arpabet", ...}] (from mouthgen.align). Keyframes are the
    phoneme onsets (canonical target each), bracketed by REST at frames 0 and n-1;
    frames between are smoothstep-interpolated.
    """
    if n <= 0:
        return []
    # keyframes as {frame: pose}; later phoneme at same frame wins
    kf = {0: dict(REST), n - 1: dict(REST)}
    for p in phon:
        f = max(0, min(n - 1, int(p["frame"])))
        kf[f] = _target(p.get("arpabet", ""))
    frames = sorted(kf)

    poses = []
    for f in range(n):
        # bracketing keyframes
        lo = frames[0]
        hi = frames[-1]
        for fr in frames:
            if fr <= f:
                lo = fr
            if fr >= f:
                hi = fr
                break
        a, b = kf[lo], kf[hi]
        u = 0.0 if hi == lo else (f - lo) / (hi - lo)
        pose = {}
        for k in _KEYS:
            v = _ss(a[k], b[k], u)
            klo, khi = _CLIP[k]
            v = max(klo, min(khi, v))
            pose[k] = round(v, round_to) if round_to is not None else v
        poses.append(pose)
    return poses
