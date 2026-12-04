"""Detection + tracking wrapper around Ultralytics YOLO and ByteTrack."""
import os

import cv2
from ultralytics import YOLO

import config


def load_model():
    path = config.MODEL_PATH
    if os.path.exists(path):
        print(f"[NEXORA] Using trained model: {path}")
        return YOLO(path), True
    print(
        "[NEXORA] WARNING: trained drone model not found. Falling back to "
        f"{config.FALLBACK_MODEL} (COCO has NO drone class - pipeline test only)."
    )
    return YOLO(config.FALLBACK_MODEL), False


def track_frame(model, frame):
    """Run detection+tracking on one frame. Returns a list of dicts."""
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=config.CONF_THRESHOLD,
        imgsz=config.IMG_SIZE,
        verbose=False,
    )[0]

    objects = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return objects

    ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
    xyxy = boxes.xyxy.tolist()
    confs = boxes.conf.tolist()
    clss = boxes.cls.int().tolist()

    for tid, (x1, y1, x2, y2), conf, c in zip(ids, xyxy, confs, clss):
        objects.append(
            {
                "id": tid,
                "cls": result.names[c],
                "conf": float(conf),
                "box": (x1, y1, x2, y2),
                "cx": (x1 + x2) / 2,
                "cy": (y1 + y2) / 2,
                "w": x2 - x1,
                "h": y2 - y1,
            }
        )
    return objects


if __name__ == "__main__":
    # Quick smoke test: python detection.py
    model, _ = load_model()
    cap = cv2.VideoCapture(config.VIDEO_SOURCE)
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        for o in track_frame(model, frame):
            x1, y1, x2, y2 = map(int, o["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{o['cls']} {o['conf']:.2f} id={o['id']}",
                        (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1)
        cv2.imshow("NEXORA Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
