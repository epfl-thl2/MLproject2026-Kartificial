# Live demo (Kartificial)

Camera (iPhone or webcam) films the TV → the screen is straightened → D3 predicts → stereo beep / voice.
Everything runs locally; the interface is a web page served by the Python program.

## Install (once, from the repository root, on a branch that contains `ml/d3`)

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate   # Python 3.11 or 3.12 (not 3.13+)
uv pip install torch==2.9.1 numpy pillow opencv-python     # opencv-python, not -headless
python -m ml.d3 fetch                                      # downloads and checks the DINOv2 weights
```

## Run

```bash
python demo/web_demo.py                          # opens http://localhost:8000
python demo/web_demo.py --input race.mp4         # adds a recorded video as a source (plan B)
python demo/web_demo.py --dummy                  # interface only, no model
```

1. **Home**: pick the camera (the iPhone is usually camera 1) and the announcements (voice, stereo beeps, mute), then **Start**.
2. **Calibration**: click the 4 corners of the game screen in order (top-left, top-right, bottom-right, bottom-left); check the straightened preview; **Confirm and go**.
3. **Live**: arrow, probabilities, history, latency. **Recalibrate** (or `c`), **Cues** (or `m`), **Stop**.

Cues (voice by default, English): "Left", "Right", "Straight" when a turn ends, "Left again" / "Right again" for a second turn on the same side; beeps: one beep in the left or right ear, a double beep for "again", a soft centred tone for straight. The newest cue always cuts the previous one. "Voice + ticks" adds a short tick in the ear of the turn every 0.35 s while the turn lasts (keep turning while it ticks; silence = straight). A direction that lasts is repeated (a turn every 3 s, straight every 6 s). The voice is pre-rendered at start-up, so it plays without synthesis delay. `--voice-name Samantha` picks the macOS voice.

Each session is saved to `~/kart-data/demo_logs/session_<time>/` (predictions.csv + the frames the model saw), to review a test afterwards; `--log-dir ""` turns it off.

Options: `--model mirror` (default: one model + mirror image, best left/right balance) · `fast` (one model, fastest) · `full` (D3: 4 models + mirror) ·
`--hz 8` predictions per second · `--source nml` (16:9 full screen) or `ghosts` · `--port 8000` ·
`--rectify-video` (the recorded video is camera footage: calibrate it too).

Cues use hysteresis: probabilities are smoothed over time; a turn starts above 55 % for 2 predictions in a row (or at once above 75 %, for short chicanes) and ends when straight is back on top (or below 35 %). Tuned on logged sessions (fewer early "right" cues, ~0.5 s before the turn).
Turn off iPhone video effects (Center Stage) so the framing never moves.

`live_demo.py` is the same pipeline in a simple OpenCV window (fallback): `python demo/live_demo.py --camera 1`.
