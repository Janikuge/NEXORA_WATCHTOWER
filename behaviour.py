"""Visual movement analysis per tracked object.

This measures APPARENT movement in image pixels. It is NOT physical drone
speed: camera motion, perspective, object size and frame rate all affect it.
"""
from collections import defaultdict, deque
import math
import time

import config


class TrackHistory:
    def __init__(self):
        self.points = defaultdict(lambda: deque(maxlen=config.HISTORY_LEN))
        self.first_seen = {}
        self.last_seen = {}

    def update(self, track_id, cx, cy, w, h, cls, conf, t=None):
        t = time.time() if t is None else t
        self.points[track_id].append((t, cx, cy, w, h, cls, conf))
        self.first_seen.setdefault(track_id, t)
        self.last_seen[track_id] = t

    def trajectory(self, track_id, n=40):
        return [(p[1], p[2]) for p in list(self.points[track_id])[-n:]]

    def stats(self, track_id, now=None):
        """Return a dict of motion statistics for one track."""
        pts = list(self.points[track_id])
        now = time.time() if now is None else now
        out = {
            "observations": len(pts),
            "duration_s": 0.0,
            "mean_conf": 0.0,
            "pixel_speed": 0.0,
            "direction_changes": 0,
            "movement": "Insufficient data",
            "stability": 0.0,
        }
        if not pts:
            return out

        out["observations"] = len(pts)
        out["duration_s"] = pts[-1][0] - pts[0][0]
        out["mean_conf"] = sum(p[6] for p in pts) / len(pts)

        recent = [p for p in pts if now - p[0] <= config.MOTION_WINDOW_S]
        if len(recent) < 2:
            return out

        dist = 0.0
        headings = []
        for a, b in zip(recent[:-1], recent[1:]):
            dx, dy = b[1] - a[1], b[2] - a[2]
            step = math.hypot(dx, dy)
            dist += step
            if step > 1.5:  # ignore jitter when computing heading
                headings.append(math.atan2(dy, dx))

        dt = recent[-1][0] - recent[0][0]
        if dt <= 0:
            return out

        out["pixel_speed"] = dist / dt

        changes = 0
        for h1, h2 in zip(headings[:-1], headings[1:]):
            diff = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
            if diff > math.radians(45):
                changes += 1
        out["direction_changes"] = changes

        out["movement"] = (
            "Low apparent movement"
            if out["pixel_speed"] < config.STATIONARY_PX_PER_S
            else "Moving"
        )
        return out
