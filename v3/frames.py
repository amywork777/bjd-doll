"""Articulated fit in the measured joint frames. Rest STLs keep Z up."""

from pathlib import Path

import cv2
import numpy as np
import trimesh as tm
from scipy.optimize import minimize

from v2.model import ankle, hip, shoulder, wrist
from v2.movement import mechanisms
from v2.movement import pose as bend
from v3.metric import (
    H,
    W,
    border,
    cast,
    iou,
    project,
    target,
)
from v3.offset import moved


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


def pose_solve(parts, cam):
    # Optimise chain rotations with a sampled projected occupancy mask.
    samples = {}
    for k, m in parts.items():
        if "_" not in k:
            continue
        v = np.asarray(m.vertices)
        samples[k] = v[:: max(1, len(v) // 3000)]

    def energy(t):
        uv = np.vstack(
            [
                project(tm.transform_points(v, pose(k, t)), cam)
                for k, v in samples.items()
            ]
        )
        mask = np.zeros((H, W), np.uint8)
        u = uv.astype(int)
        mask[u[:, 1], u[:, 0]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((6, 6), "uint8"))
        return -np.count_nonzero(mask * target) + np.count_nonzero(mask * (~target))

    return minimize(
        energy,
        np.zeros(8),
        method="Powell",
        bounds=[(-15, 14), (-9, 9), (-19, 19), (-19, 19)] * 2,
        options={"maxiter": 3, "xtol": 0.18},
    ).x


def posed(parts, angles):
    return tm.util.concatenate(
        [m.copy().apply_transform(pose(k, angles)) for k, m in parts.items()]
    )


def template():
    return {f.stem: tm.load_mesh(f) for f in sorted(Path("out/v2").glob("*.stl"))}


if __name__ == "__main__":
    parts = template()
    cam = np.load("scratch/cam.npy")
    angles = pose_solve(parts, cam)
    print(angles, flush=True)
    m = posed(parts, angles)
    z, im = cast(m, cam, shade=True)
    im[border(target)] = [0, 255, 0]
    print(iou(z > 0))
    cv2.imwrite("scratch/pose.png", im)
    np.save("scratch/pose.npy", angles)


def refine_pose(parts, cam, angles):
    # Coordinate descent on the actual assembled surface. Static depth masks
    # are cached since occupancy is the union, independent of occlusion.
    angles = np.r_[angles[:8], np.zeros(4), angles[12] if len(angles) > 12 else 0.0]
    for spread in [3.0, 1.0, 0.5]:
        for i in [0, 4, 1, 5, 3, 7, 2, 6]:
            side = "left_" if i < 4 else "right_"
            names = [
                ["upper_arm", "forearm", "elbow", "hand"],
                ["thigh", "knee", "shin", "foot"],
                ["foot"],
                ["hand"],
            ][i % 4]
            dynamic = {side + n: parts[side + n] for n in names}
            static = (
                cast(
                    posed({k: m for k, m in parts.items() if k not in dynamic}, angles),
                    cam,
                )
                > 0
            )
            candidates = []
            for v in angles[i] + np.arange(-3, 4) * spread:
                if not (-20 <= v <= (15 if i % 4 < 2 else 20)):
                    continue
                a = angles.copy()
                a[i] = v
                index = 8 + i // 4 * 2 + i % 2
                flexes = (
                    [angles[index]]
                    if i % 4 >= 2
                    else np.unique(
                        np.clip(angles[index] + np.arange(-2, 3) * spread * 2, 0, 24)
                    )
                )
                for flex in flexes:
                    a[index] = flex
                    z = cast(posed(dynamic, a), cam)
                    candidates.append((iou(static | (z > 0)), v, flex))
            val, angles[i], angles[index] = max(candidates)
            print(i, val, angles[i], flush=True)
    return angles
