"""Transfer generated shapes onto the joint-compatible cage, keeping bearing lands rigid."""

import itertools
import sys

import cv2
import numpy as np
import trimesh as tm

from v2.check import joint_specs, routes
from v3.frames import pose, posed, template
from v3.metric import border, cast, field, iou, matrix, project, sample, target, view
from v3.offset import offset
from v3.sculpt import generated_head, j, profiles, source


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def weight(k, v):
    if k.endswith(("elbow", "knee")):
        return np.zeros((len(v), 1))
    if k == "head":
        return ramp((np.linalg.norm(v - j.neck, axis=1) - 6) / 4)[:, None]
    w = np.ones(len(v))
    for name, c, r, m, f in joint_specs():
        if k not in [m, f]:
            continue
        d = np.linalg.norm(v - c, axis=1)
        w *= ramp((d - r - (1.86 if k == f else 0.55)) / 3.6)
    if k == "chest":
        w *= ramp((247 - v[:, 2]) / 6)
    if k.endswith(("upper_arm", "forearm", "shin", "thigh")):
        for name, points in routes():
            if not name.startswith(k.split("_")[0]):
                continue
            for a, b in itertools.pairwise(points):
                if np.any(np.maximum(a, b) < v.min(0) - 6) or np.any(
                    np.minimum(a, b) > v.max(0) + 6
                ):
                    continue
                e = b - a
                vec = v - a
                t = np.clip(np.sum(vec * e, axis=1) / (e @ e), 0, 1)
                w *= ramp((np.linalg.norm(vec - t[:, None] * e, axis=1) - 3.2) / 2.5)
    if k.endswith(("hand", "foot")):
        pin = j.hand_pin if k.endswith("hand") else j.foot_pin
        w *= ramp((np.abs(v[:, 2] - pin[2]) - 1) / 3.5)
    if k.endswith("thigh"):
        w *= ramp((165 - v[:, 2]) / 11)
    if k == "pelvis":
        w *= ramp((v[:, 2] - 180) / 6)
    return w[:, None]


def shift(k, v, cam, angles, fields, wrap, w, initial=False):
    T = pose(k, angles)
    side = -1 if k.startswith("left") else 1
    mirror = np.array([side, 1, 1])
    x = v.copy()
    if wrap:
        delta = wrap(v * mirror) * mirror
        x += w * delta * (0.36 if k in ("chest", "pelvis") else 0.72)
    if initial:
        x += offset(k, v)
    for f in fields:
        world = tm.transform_points(x, T)
        u = project(world, cam)
        delta = sample(f, u) @ matrix(cam)[:2] @ T[:3, :3]
        x += w * delta * view(world, cam)[:, 2:] / cam[3]
    if k == "head":
        x[:, 2] += (300 - x[:, 2].max()) * ramp((x[:, 2] - 288) / 9)
    if k.endswith("foot") and k.startswith("left"):
        x[:, 2] -= x[:, 2].min() * ramp((12 - v[:, 2]) / 8)
    return x


def rig(seed, cam, angles):
    raw = source(seed)
    parts = template()
    del parts["headcap"]
    parts["head"] = generated_head(raw, cam)
    wraps = {
        k: profiles(raw, k)
        for k in ("shin", "thigh", "upper_arm", "forearm", "chest", "pelvis")
    }
    weights = {k: weight(k, m.vertices) for k, m in parts.items()}
    shapes = {}
    for k, m in parts.items():
        s = m.copy()
        s.vertices = shift(
            k,
            m.vertices,
            cam,
            angles,
            [],
            wraps.get(k.split("_", 1)[-1]),
            weights[k],
            True,
        )
        shapes[k] = s

    fields = []
    hist = []
    for sigma in [
        16,
        14,
        12,
        10,
        9,
        8,
        7,
        6,
        6,
        5,
        5,
        5,
        4,
        4,
        4,
        3.5,
        3.5,
        3,
        3,
        3,
        3,
    ]:
        assembly = posed(shapes, angles)
        z = cast(assembly, cam)
        hist.append(round(iou(z > 0), 6))
        print(sigma, hist[-1], flush=True)
        f = field(z > 0, sigma)
        # Do not fit the stand or the dark split between the thighs.
        f[397:459, 272:326] = 0
        fields.append(f)
        for k, m in shapes.items():
            m.vertices = shift(k, m.vertices, cam, angles, [f], None, weights[k])
    z, im = cast(posed(shapes, angles), cam, shade=True)
    im[border(target)] = [0, 255, 0]
    cv2.imwrite("scratch/rig.png", im)
    np.savez("scratch/fields.npz", fields=fields, hist=hist)
    return parts, wraps, fields, hist


if __name__ == "__main__":
    rig(int(sys.argv[1]), np.load("scratch/cam.npy"), np.load("scratch/pose.npy"))
