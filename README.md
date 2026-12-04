# NEXORA WATCHTOWER

Visual drone detection, tracking and behaviour verification for critical
infrastructure. Detection and decision support only: it never declares a drone
hostile and never triggers countermeasures. A human operator verifies alerts.

Research question: does combining detection, persistent tracking and temporal
evidence reduce false alerts compared with single-frame detection?

## Quick start

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

python camera_test.py            # 1. camera works?
python camera_test.py clip.mp4   #    recorded video works?
python detection.py              # 2. detector runs (baseline COCO model, no drone class)
python main.py                   # 3. full pipeline with window
```

Dashboard (two terminals):

```bash
python main.py --no-window       # terminal 1: pipeline
streamlit run dashboard.py       # terminal 2: dashboard
```

## Files

| File | Purpose |
|---|---|
| config.py | all thresholds, paths, video source |
| detection.py | YOLO + ByteTrack wrapper |
| behaviour.py | apparent movement, direction changes, stability |
| alerts.py | explainable OBSERVATION / VERIFICATION / PRIORITY engine |
| main.py | pipeline: video -> detect/track -> behaviour -> alert -> log |
| dashboard.py | Streamlit UI reading the pipeline's output files |
| train.py | fine-tune YOLO on the drone dataset |
| evaluate.py | single-frame vs temporal alert experiment |
| results/ | detection_logs.csv, evaluation.csv, live_state.json |

## Dataset layout (YOLO format)

```
datasets/drone_detection/images/{train,val}/*.jpg
datasets/drone_detection/labels/{train,val}/*.txt
datasets/drone_detection/data.yaml   (classes: 0 drone, 1 bird, 2 aircraft)
```

Check each dataset's licence before using it in your submission. Keep test
videos out of train/val so the evaluation is honest.

## Experiment

1. Put test clips in `recordings/`.
2. Create `results/clips.csv`:
   ```
   path,has_drone
   recordings/drone_01.mp4,1
   recordings/bird_01.mp4,0
   recordings/empty_sky.mp4,0
   ```
3. `python evaluate.py` -> `results/evaluation.csv`. Report the measured values only.

## Limits to state in the report

- Pixel motion is not physical speed (camera motion, perspective, resolution).
- Alert thresholds are prototype values calibrated on your own test set.
- Filming a screen is a video-in-the-loop test, not an outdoor field test.
- Fly a real drone only where it is legally permitted.
