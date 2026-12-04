"""Step 1: prove the camera (or a recorded video) works.

Usage:
    python camera_test.py            # webcam 0
    python camera_test.py 1          # webcam 1
    python camera_test.py clip.mp4   # recorded video
"""
import sys

import cv2

from utils.video import open_source

source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = open_source(source)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("NEXORA - Camera Test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
