"""Articulated fit in the measured joint frames. Rest STLs keep Z up."""

import numpy as np
import trimesh as tm

from v2.model import ankle, hip, shoulder, wrist
from v2.movement import mechanisms
from v2.movement import pose as bend
from v4.offset import moved


def pose(k, angles):
    torso = (
        tm.transformations.rotation_matrix(np.radians(angles[12]), [0, 0, 1])
        if len(angles) == 13
        else np.eye(4)
    )
    if k == "chest":
        return torso
    if "_" not in k:
        return np.eye(4)
    side, bone = k.split("_", 1)
    sign = 1 if side == "right" else -1
    mir = np.array([sign, 1, 1])
    a, b, c, d = angles[4:8] if sign == 1 else angles[:4]
    arm = bone in ["hand", "forearm", "elbow", "upper_arm"]

    def rot(center, x):
        return tm.transformations.rotation_matrix(
            np.radians(x), [1, 0, 0], center * mir
        )

    mat = rot(shoulder, a) if arm else rot(hip, b)
    if len(angles) >= 12:
        label = side + ("_elbow" if arm else "_knee")
        link, top, low, tip, upper, lower, direction = next(
            j for j in mechanisms() if j[0] == label
        )
        joint = (link, top, low, tip, moved(link, upper), moved(link, lower), direction)
        flexion = angles[8 + (2 if sign == 1 else 0) + (0 if arm else 1)]
        mat = mat @ bend(joint, flexion).get(k, np.eye(4))
    if bone == "foot":
        mat = mat @ tm.transformations.rotation_matrix(
            np.radians(c), [1, 0, 0], moved(k, ankle * mir)
        )
    if bone == "hand":
        mat = mat @ tm.transformations.rotation_matrix(
            np.radians(d), [1, 0, 0], moved(k, wrist * mir)
        )
    return torso @ mat if arm else mat
