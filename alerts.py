"""Rule-based, explainable alert engine.

Thresholds are prototype values, not validated threat probabilities.
The engine never decides an object is hostile; a human operator verifies.
"""
import config

OBSERVATION = "OBSERVATION"
VERIFICATION = "VERIFICATION"
PRIORITY = "PRIORITY ALERT"


def generate_alert(cls, mean_conf, observations, stability):
    """Return (level, reason) for one tracked object."""
    if cls not in config.DRONE_CLASSES:
        return OBSERVATION, f"class '{cls}' is not a drone class"

    if observations < config.MIN_OBSERVATIONS:
        return OBSERVATION, f"only {observations} observations (<{config.MIN_OBSERVATIONS})"

    if mean_conf < config.VERIFY_CONF:
        return OBSERVATION, f"mean confidence {mean_conf:.2f} < {config.VERIFY_CONF}"

    if (
        mean_conf >= config.PRIORITY_CONF
        and observations >= config.PRIORITY_MIN_OBS
        and stability >= config.STABLE_MIN_RATIO
    ):
        return PRIORITY, (
            f"conf {mean_conf:.2f}, {observations} obs, "
            f"stability {stability:.2f}: consistent drone-like track"
        )

    return VERIFICATION, (
        f"drone-like (conf {mean_conf:.2f}, {observations} obs, "
        f"stability {stability:.2f}) but evidence not yet sufficient"
    )


def single_frame_alert(cls, conf):
    """Baseline for the experiment: alert on any single drone detection."""
    return cls in config.DRONE_CLASSES and conf >= config.VERIFY_CONF
