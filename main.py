"""NEXORA WATCHTOWER - main processing pipeline.

Acquire video -> detect+track -> behaviour analysis -> alerts -> log + live state.
The Streamlit dashboard only READS the files written here; it never opens the camera.

Usage:
    python main.py                       # webcam from config.VIDEO_SOURCE
    python main.py --source clip.mp4     # recorded video
    python main.py --source 0 --no-window
"""
import argparse
import csv
import json
import time
from collections import deque

import cv2

import alerts
import config
from behaviour import TrackHistory
from detection import load_model, track_frame
from utils.video import open_source

LOG_FIELDS = [
    "timestamp", "frame", "object_id", "class", "confidence",
    "mean_conf", "observations", "movement", "pixel_speed",
    "alert", "reason",
]

COLORS = {
    alerts.OBSERVATION: (200, 200, 200),
    alerts.VERIFICATION: (0, 200, 255),
    alerts.PRIORITY: (0, 0, 255),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(config.VIDEO_SOURCE))
    p.add_argument("--no-window", action="store_true", help="headless (dashboard only)")
    p.add_argument("--max-frames", type=int, default=config.MAX_FRAMES)
    return p.parse_args()


def main():
    args = parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)

    model, trained = load_model()
    cap = open_source(args.source)
    history = TrackHistory()

    # frames in which each track was seen, for the stability ratio
    seen_frames = {}
    recent_alert_level = {}

    new_file = not config.EVENT_LOG.exists()
    log_f = open(config.EVENT_LOG, "a", newline="")
    writer = csv.DictWriter(log_f, fieldnames=LOG_FIELDS)
    if new_file:
        writer.writeheader()

    frame_no = 0
    fps_window = deque(maxlen=30)
    alert_counts = {alerts.OBSERVATION: 0, alerts.VERIFICATION: 0, alerts.PRIORITY: 0}

    print("[NEXORA] Running. Press q in the window (or Ctrl+C) to stop.")
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1

            objects = track_frame(model, frame)
            now = time.time()
            panel = []

            for o in objects:
                tid = o["id"]
                if tid is None:      # tracker has not assigned an ID yet
                    continue
                history.update(tid, o["cx"], o["cy"], o["w"], o["h"],
                               o["cls"], o["conf"], now)
                seen_frames.setdefault(tid, deque(maxlen=30)).append(frame_no)

                st = history.stats(tid, now)
                window = seen_frames[tid]
                span = frame_no - window[0] + 1
                stability = len(window) / span if span else 0.0

                level, reason = alerts.generate_alert(
                    o["cls"], st["mean_conf"], st["observations"], stability
                )

                # log on every alert-level change, plus once per second per track
                key = (tid, level)
                if recent_alert_level.get(tid) != level or frame_no % 30 == 0:
                    recent_alert_level[tid] = level
                    alert_counts[level] += 1
                    writer.writerow({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "frame": frame_no,
                        "object_id": tid,
                        "class": o["cls"],
                        "confidence": round(o["conf"], 3),
                        "mean_conf": round(st["mean_conf"], 3),
                        "observations": st["observations"],
                        "movement": st["movement"],
                        "pixel_speed": round(st["pixel_speed"], 1),
                        "alert": level,
                        "reason": reason,
                    })
                    log_f.flush()

                panel.append({
                    "id": tid, "class": o["cls"], "conf": round(o["conf"], 3),
                    "movement": st["movement"], "alert": level, "reason": reason,
                })

                # draw
                x1, y1, x2, y2 = map(int, o["box"])
                color = COLORS[level]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"#{tid} {o['cls']} {o['conf']:.2f} {level}",
                            (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1)
                traj = history.trajectory(tid)
                for a, b in zip(traj[:-1], traj[1:]):
                    cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                             color, 1)

            fps_window.append(time.time() - t0)
            fps = len(fps_window) / sum(fps_window) if sum(fps_window) else 0.0

            label = "video-in-the-loop / test" if not str(args.source).isdigit() else "live"
            cv2.putText(frame, f"FPS {fps:.1f} | {label}" +
                        ("" if trained else " | BASELINE MODEL (no drone class)"),
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

            # state for the dashboard
            cv2.imwrite(str(config.LIVE_FRAME), frame)
            state = {
                "updated": time.time(),
                "frame": frame_no,
                "fps": round(fps, 1),
                "trained_model": trained,
                "detected": len(objects),
                "tracked": len(panel),
                "alert_counts": alert_counts,
                "objects": panel,
            }
            tmp = config.LIVE_STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(config.LIVE_STATE)

            if not args.no_window:
                cv2.imshow("NEXORA WATCHTOWER (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frame_no >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        log_f.close()
        cv2.destroyAllWindows()
        print(f"[NEXORA] Stopped after {frame_no} frames. Log: {config.EVENT_LOG}")


if __name__ == "__main__":
    main()
