"""Move whole bearings together, interpolating only along the shafts."""

import numpy as np


def offset(k, v):
    side, _, name = k.partition("_")
    if not name or name in ("chest", "pelvis"):
        return np.zeros_like(v)
    left = side == "left"
    z = v[:, 2]
    elbow = np.array([-0.65, 0, 0.95] if left else [-3.1, 0.55, -0.75])
    wrist = np.array([-0.5, 0, 2.0] if left else [-3.65, 0.0, 2.8])
    knee = np.array([-0.9, 0, -3.2] if left else [1.0, 0.0, 0.0])
    ankle = np.array([1.8, 0.0, 0.0] if left else [2.0, 0.0, 5.2])
    if name in ["hand", "foot", "elbow", "knee"]:
        return np.broadcast_to(
            {"hand": wrist, "foot": ankle, "elbow": elbow, "knee": knee}[name], v.shape
        )
    lo, hi, start, end = {
        "upper_arm": (207, 223, elbow, 0),
        "forearm": (165, 189, wrist, elbow),
        "thigh": (116, 160, knee, 0),
        "shin": (33, 94, ankle, knee),
    }[name]
    t = np.clip((z - lo) / (hi - lo), 0, 1)[:, None]
    return (1 - t) * start + t * end


def moved(k, point):
    return point + offset(k, np.array([point]))[0]
