"""Optional stage — transcript + audio -> word spans + phoneme track.

Powers the karaoke caption and phoneme HUD. Two pieces:
  * word timing: torchaudio MMS_FA forced alignment (char-level, ~50Hz emission,
    same clock as the EMA), aggregated to per-word frame spans.
  * phonemes: cmudict ARPABET pronunciation per word, distributed across the
    word's aligned frame span, mapped to IPA + articulatory features.

Needs a transcript (the mouth animation does not). Returns dicts matching the
shapes build_player.py emitted:
  words: [{"w", "f0", "f1"}]
  phon:  [{"t","frame","ipa","arpabet","word","manner","place","voicing"}]
"""
import os
import re

_ALIGNER = None
_G2P = None

# ARPABET (stress-stripped) -> (IPA, manner, place, voicing).
# `place` strings intentionally contain the substrings the frontend gesture()
# switch looks for (bilabial / sibilant / labiodental / velar / retroflex / lateral).
ARPA = {
    # stops
    "P": ("p", "stop", "bilabial", "voiceless"), "B": ("b", "stop", "bilabial", "voiced"),
    "T": ("t", "stop", "alveolar", "voiceless"), "D": ("d", "stop", "alveolar", "voiced"),
    "K": ("k", "stop", "velar", "voiceless"), "G": ("ɡ", "stop", "velar", "voiced"),
    # affricates
    "CH": ("tʃ", "affricate", "postalveolar", "voiceless"),
    "JH": ("dʒ", "affricate", "postalveolar", "voiced"),
    # fricatives
    "F": ("f", "fricative", "labiodental", "voiceless"), "V": ("v", "fricative", "labiodental", "voiced"),
    "TH": ("θ", "fricative", "dental", "voiceless"), "DH": ("ð", "fricative", "dental", "voiced"),
    "S": ("s", "fricative", "alveolar (sibilant)", "voiceless"),
    "Z": ("z", "fricative", "alveolar (sibilant)", "voiced"),
    "SH": ("ʃ", "fricative", "postalveolar (sibilant)", "voiceless"),
    "ZH": ("ʒ", "fricative", "postalveolar (sibilant)", "voiced"),
    "HH": ("h", "fricative", "glottal", "voiceless"),
    # nasals
    "M": ("m", "nasal", "bilabial", "voiced"), "N": ("n", "nasal", "alveolar", "voiced"),
    "NG": ("ŋ", "nasal", "velar", "voiced"),
    # approximants
    "L": ("l", "approximant", "alveolar lateral", "voiced"),
    "R": ("ɹ", "approximant", "postalveolar/retroflex", "voiced"),
    "W": ("w", "approximant", "labiovelar glide", "voiced"),
    "Y": ("j", "approximant", "palatal glide", "voiced"),
    # vowels
    "AA": ("ɑ", "vowel", "low back", "voiced"), "AE": ("æ", "vowel", "low front", "voiced"),
    "AH": ("ʌ", "vowel", "mid central (schwa/wedge)", "voiced"),
    "AO": ("ɔ", "vowel", "low-mid back rnd", "voiced"),
    "EH": ("ɛ", "vowel", "mid front", "voiced"),
    "ER": ("ɝ", "vowel", "mid central rhotic", "voiced"),
    "IH": ("ɪ", "vowel", "near-high front", "voiced"),
    "IY": ("iː", "vowel", "high front", "voiced"),
    "UH": ("ʊ", "vowel", "near-high back rnd", "voiced"),
    "UW": ("u", "vowel", "high back rnd", "voiced"),
    # diphthongs
    "AW": ("aʊ", "diphthong", "low→high back rnd", "voiced"),
    "AY": ("aɪ", "diphthong", "low→high front", "voiced"),
    "EY": ("eɪ", "diphthong", "mid→high front", "voiced"),
    "OW": ("oʊ", "diphthong", "mid→high back rnd", "voiced"),
    "OY": ("ɔɪ", "diphthong", "mid back→high front", "voiced"),
}


def _ensure_ssl():
    # MMS_FA weight download hits a cert error on this Mac without certifi's bundle.
    if not os.environ.get("SSL_CERT_FILE"):
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()


def _get_aligner():
    global _ALIGNER
    if _ALIGNER is None:
        _ensure_ssl()
        import torchaudio
        b = torchaudio.pipelines.MMS_FA
        _ALIGNER = (b.get_model(), b.get_tokenizer(), b.get_aligner())
    return _ALIGNER


def _get_g2p():
    global _G2P
    if _G2P is None:
        import cmudict
        _G2P = cmudict.dict()
    return _G2P


def _norm_mms(w):
    return re.sub("[^a-z]", "", w.lower())          # MMS dict = a-z only


def _g2p_key(w):
    return re.sub(r"^[^a-z']+|[^a-z']+$", "", w.lower())   # keep internal apostrophes


def align(audio_path, transcript, fps):
    """audio + transcript -> {"words":[...], "phon":[...]}.

    All frames are on the EMA clock (round(seconds * fps)) so they line up with
    the poses / player slider. Raises on hard failure; caller may treat missing
    alignment as non-fatal.
    """
    import librosa
    import torch
    model, tok, aligner = _get_aligner()

    wav, sr = librosa.load(audio_path, sr=16000, mono=True)
    wt = torch.from_numpy(wav).float().unsqueeze(0)
    with torch.inference_mode():
        emission, _ = model(wt)
    T_emit = emission.size(1)
    sec_per = len(wav) / sr / T_emit                 # seconds per emission frame

    pairs = [(w, _norm_mms(w)) for w in transcript.split()]
    pairs = [(d, n) for d, n in pairs if n]          # drop tokens that normalize empty
    if not pairs:
        return {"words": [], "phon": []}
    disp = [d for d, _ in pairs]
    norm = [n for _, n in pairs]

    spans = aligner(emission[0], tok(norm))          # list per word of char TokenSpans

    g2p = _get_g2p()
    words, phon = [], []
    for d, sp in zip(disp, spans):
        f0 = round(sp[0].start * sec_per * fps)
        f1 = round(sp[-1].end * sec_per * fps)
        words.append({"w": d, "f0": f0, "f1": f1})

        pron = g2p.get(_g2p_key(d))
        if not pron:
            continue
        arps = [re.sub(r"\d", "", s) for s in pron[0]]
        n = len(arps)
        for i, a in enumerate(arps):
            fr = f0 if n == 1 else round(f0 + i * (f1 - f0) / (n - 1))
            ipa, manner, place, voicing = ARPA.get(a, (a.lower(), "?", "?", "?"))
            phon.append({"t": round(fr / fps, 3), "frame": fr, "ipa": ipa, "arpabet": a,
                         "word": _g2p_key(d), "manner": manner, "place": place, "voicing": voicing})
    phon.sort(key=lambda p: p["frame"])
    return {"words": words, "phon": phon}
