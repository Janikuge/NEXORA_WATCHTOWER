"""Experiment: does temporal evidence reduce false alerts vs single-frame alerts?

Run the pipeline over labelled test clips and compare two alert strategies:
  A) single-frame: alert on any drone detection >= VERIFY_CONF
  B) NEXORA: alert only when a TRACK reaches VERIFICATION or PRIORITY ALERT

Ground truth is a per-clip label: does the clip contain a drone (1) or not (0)?
Create a CSV  results/clips.csv  with columns:  path,has_drone
e.g.
    recordings/drone_01.mp4,1
    recordings/bird_01.mp4,0
    recordings/empty_sky.mp4,0

Usage:  python evaluate.py
Writes: results/evaluation.csv  (REAL measured values only)
"""
import csv
import time

import pandas as pd

import alerts
import config
from behaviour import TrackHistory
from detection import load_model, track_frame
from utils.video import open_source


def run_clip(model, path):
    cap = open_source(path)
    history = TrackHistory()
    seen = {}
    frames = 0
    single_alert_frames = 0
    temporal_alert_frames = 0
    max_level = alerts.OBSERVATION
    ids_seen = set()
    t0 = time.time()

    from collections import deque
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        now = frames / 30.0  # deterministic clock so results are repeatable
        objs = track_frame(model, frame)
        frame_single = False
        frame_temporal = False

        for o in objs:
            if alerts.single_frame_alert(o["cls"], o["conf"]):
                frame_single = True
            if o["id"] is None:
                continue
            ids_seen.add(o["id"])
            history.update(o["id"], o["cx"], o["cy"], o["w"], o["h"],
                           o["cls"], o["conf"], now)
            win = seen.setdefault(o["id"], deque(maxlen=30))
            win.append(frames)
            st = history.stats(o["id"], now)
            span = frames - win[0] + 1
            level, _ = alerts.generate_alert(
                o["cls"], st["mean_conf"], st["observations"], len(win) / span
            )
            if level != alerts.OBSERVATION:
                frame_temporal = True
                if level == alerts.PRIORITY:
                    max_level = alerts.PRIORITY
                elif max_level != alerts.PRIORITY:
                    max_level = alerts.VERIFICATION

        single_alert_frames += frame_single
        temporal_alert_frames += frame_temporal

    cap.release()
    elapsed = time.time() - t0
    return {
        "frames": frames,
        "fps": round(frames / elapsed, 1) if elapsed else 0,
        "single_alert_frames": single_alert_frames,
        "temporal_alert_frames": temporal_alert_frames,
        "max_level": max_level,
        "unique_track_ids": len(ids_seen),
    }


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def main():
    clips = pd.read_csv(config.RESULTS_DIR / "clips.csv")
    model, trained = load_model()
    if not trained:
        print("WARNING: baseline model - numbers below are NOT drone results.")

    rows = []
    for _, c in clips.iterrows():
        print("Processing", c["path"])
        r = run_clip(model, c["path"])
        r.update(path=c["path"], has_drone=int(c["has_drone"]))
        # clip-level decision: did the method raise an alert anywhere in the clip?
        r["single_alert"] = int(r["single_alert_frames"] > 0)
        r["temporal_alert"] = int(r["max_level"] != alerts.OBSERVATION)
        rows.append(r)

    df = pd.DataFrame(rows)
    out = []
    for name, col in [("single_frame", "single_alert"), ("nexora_temporal", "temporal_alert")]:
        tp = int(((df[col] == 1) & (df.has_drone == 1)).sum())
        fp = int(((df[col] == 1) & (df.has_drone == 0)).sum())
        fn = int(((df[col] == 0) & (df.has_drone == 1)).sum())
        p, r_, f = prf(tp, fp, fn)
        out.append({"method": name, "TP": tp, "FP": fp, "FN": fn,
                    "precision": p, "recall": r_, "f1": f,
                    "clips": len(df), "mean_fps": round(df.fps.mean(), 1)})

    pd.DataFrame(out).to_csv(config.EVAL_CSV, index=False)
    df.to_csv(config.RESULTS_DIR / "evaluation_per_clip.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))
    print("Saved", config.EVAL_CSV)


if __name__ == "__main__":
    main()
