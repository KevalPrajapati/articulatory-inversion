# Acoustic-to-Articulatory Inversion PoC Setup

This PoC uses Berkeley Speech Group's SPARC package (`speech-articulatory-coding`) to predict 12-channel EMA articulator trajectories from a `.wav` file.

## Environment

```bash
cd /Users/keval/aai
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install speech-articulatory-coding librosa soundfile matplotlib scipy numpy torch torchaudio
```

The current workspace already has this environment under `/Users/keval/aai/venv`.

## Run

```bash
source /Users/keval/aai/venv/bin/activate
python run_demo.py samples/tea.wav --out-dir outputs --model en --device cpu
```

The first run downloads SPARC weights from Hugging Face plus `microsoft/wavlm-large`, so it can take a while and use several GB of cache space.

Outputs:

- `outputs/<name>_ema.npy`: `[T, 12]` predicted EMA array at 50 Hz.
- `outputs/<name>_trajectories.png`: all 12 channels over time.
- `outputs/<name>_midsagittal.gif`: six articulator points animated in the mid-sagittal plane.

## 3D Viewer

The Three.js viewer needs HTTP because browsers block `fetch("ema_data.json")` from `file://` pages.

To refresh the viewer from a new EMA output:

```bash
source /Users/keval/aai/venv/bin/activate
python export_viewer_data.py --input outputs/tea_ema.npy --output viewer/ema_data.json
```

```bash
python serve_viewer.py
```

Then open:

```text
http://127.0.0.1:8765
```

## Ideal Target Animation

The American English `think` target is data-driven:

- `viewer/think_american_target.json`: hand-authored ideal `[T, 12]` articulatory data plus phoneme timing metadata.
- `viewer/think_american_player.js`: maps the 12 channels into the animated mouth drawing.
- `viewer/think_american_sample.html`: visual shell that loads the JSON and player.

Regenerate the perfect target data with:

```bash
source /Users/keval/aai/venv/bin/activate
python generate_think_american_target.py
```

Open:

```text
http://127.0.0.1:8765/think_american_sample.html
```

## EMA Channel Order

The SPARC inversion model returns the same 12-dimensional order used by Berkeley articulatory coding examples:

1. tongue dorsum x, y
2. tongue body x, y
3. tongue tip x, y
4. lower incisor x, y
5. upper lip x, y
6. lower lip x, y

The values are normalized model outputs, not physical millimeters.
