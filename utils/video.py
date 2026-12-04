"""Video source helpers."""
import cv2


def open_source(source):
    """Open a webcam index or a video file path. Raises if it cannot open."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source!r}")
    return cap


def source_fps(cap, default=30.0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and fps > 1 else default
