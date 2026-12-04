"""Central configuration for NEXORA WATCHTOWER.

Change values here instead of editing the other modules.
"""
from pathlib import Path

ROOT = Path(__file__).parent

# ---- Model ----------------------------------------------------------------
# Baseline COCO model (no drone class!). After training, point this at
# results/nexora_drone_model/weights/best.pt
MODEL_PATH = str(ROOT / "results" / "nexora_drone_model" / "weights" / "best.pt")
FALLBACK_MODEL = "yolov8n.pt"

# Class names expected from the trained model. The alert engine treats
# DRONE_CLASSES as the target; everything else only reduces false alarms.
DRONE_CLASSES = {"drone"}
CONF_THRESHOLD = 0.25      # raw detector threshold (low on purpose; alerts filter later)
IMG_SIZE = 640             # raise to 960/1280 for small, distant drones (slower)

# ---- Video ----------------------------------------------------------------
# 0 = default webcam, 1 = second camera, or a path such as "recordings/test1.mp4"
VIDEO_SOURCE = 0
MAX_FRAMES = None          # set an int to stop early (useful for experiments)

# ---- Behaviour analysis ---------------------------------------------------
HISTORY_LEN = 60           # observations kept per track
MOTION_WINDOW_S = 2.0      # window used for apparent speed / direction changes
STATIONARY_PX_PER_S = 10.0  # below this the object looks stationary in the image

# ---- Alert engine (prototype thresholds - calibrate on your test set!) ----
MIN_OBSERVATIONS = 3       # frames a track must exist before leaving OBSERVATION
VERIFY_CONF = 0.50         # mean confidence needed for VERIFICATION
PRIORITY_CONF = 0.75       # mean confidence needed for PRIORITY ALERT
PRIORITY_MIN_OBS = 15      # observations needed for PRIORITY ALERT
STABLE_MIN_RATIO = 0.8     # fraction of recent frames the track must be seen

# ---- Outputs --------------------------------------------------------------
RESULTS_DIR = ROOT / "results"
EVENT_LOG = RESULTS_DIR / "detection_logs.csv"
LIVE_STATE = RESULTS_DIR / "live_state.json"
LIVE_FRAME = RESULTS_DIR / "live_frame.jpg"
EVAL_CSV = RESULTS_DIR / "evaluation.csv"
