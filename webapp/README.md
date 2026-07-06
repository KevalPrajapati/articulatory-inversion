# webapp — record/upload your voice → animated midsagittal mouth

A browser front-end for the `mouthgen` pipeline. Record from the mic (or upload
an audio file) and it runs SPARC acoustic-to-articulatory inversion server-side,
then animates the tongue/jaw/lips on an HTML canvas, **synced to your audio**.

This is the live, any-audio version of `generation_player.html` (which had one
utterance hard-baked in).

## Run

```bash
source venv/bin/activate
python -m webapp.server        # loads the SPARC model once, then serves
# open http://127.0.0.1:8000
```

No pip installs needed — the server uses only the Python stdlib (`http.server`)
plus the local `mouthgen` package. Audio decoding (incl. browser webm/opus) goes
through librosa/ffmpeg, so `ffmpeg` should be on PATH for recorded clips.

## How it works

```
browser: MediaRecorder / file upload  (+ optional transcript textbox)
   │  POST /generate?t=<transcript>  (raw audio bytes, X-Audio-Ext header)
   ▼
server.py  → mouthgen.invert (SPARC)     → mouthgen.ema_to_player_poses
   │        → mouthgen.align (if transcript) → words + phoneme track
   │  JSON { fr, n, duration, poses:[{jaw,tipx,tipy,dors,body,blade,
   │           ul_dy,ll_dy,ul_dx,ll_dx}, ...],
   │         words:[{w,f0,f1}], phon:[{frame,ipa,arpabet,manner,place,voicing}] }
   ▼
index.html: canvas renderer (port of perfect_mouth.draw, independent-lip model).
   The <audio> element is the clock — frame = round(audio.currentTime * fr) —
   so the mouth stays in lock-step with playback. Play/pause/scrub/step/speed.
   Karaoke caption highlights the active word; phoneme HUD shows IPA + gesture.
```

## Transcript → caption + phoneme HUD

The transcript textbox is **optional** — leave it blank and you get just the
animated mouth. If you type what was said, the server runs forced alignment
(`mouthgen.align`, torchaudio MMS_FA) for per-word frame spans and cmudict G2P
for the phoneme track, so the karaoke caption and phoneme HUD light up in sync.
MMS_FA weights download on first captioned request (needs network once);
alignment failure is non-fatal — the mouth still returns.

## Verified

Posting the reference WAV reproduces `generation_player.html` frame-for-frame
(pose 0 = jaw 0.348, tipx 68.01, …), 169 frames @ 49.7 Hz. Browser-format
webm/opus decodes to the identical result.

## Possible next steps

- **Auto-transcription (ASR):** the transcript is typed by hand today. Wiring in
  Whisper (not installed) would remove that step and caption arbitrary audio
  with no user input.
- **Phoneme timing:** phonemes are currently spread evenly across each word's
  aligned span. A phoneme-level aligner would tighten the HUD timing further.
