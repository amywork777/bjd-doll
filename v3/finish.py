"""Residual outer-surface shape keys with all working surfaces locked."""

import itertools
import json

import numpy as np
import trimesh as tm

from v3.build import fair
from v3.check import joint_specs, routes
from v3.frames import pose, posed
from v3.keys import bake
from v3.metric import (
    cast,
    field,
    iou,
    matrix,
    out,
    project,
    sample,
    view,
)
from v3.register import ramp


def guard(k, v):
    if k.endswith(("elbow", "knee", "hand", "head", "headcap")):
        return np.zeros((len(v), 1))
    w = np.ones(len(v))
    for name, c, r, m, f in joint_specs():
        if k not in (m, f):
            continue
        d = np.linalg.norm(v - c, axis=1)
        margin = 1.85 if k == f else 0.5
        if "shoulder" in name:
            margin = 4
        if "knee" in name or "elbow" in name:
            margin = 3.1
        w *= ramp((d - r - margin) / 3)
    for name, points in routes():
        for a, b in itertools.pairwise(points):
            if np.any(np.maximum(a, b) < v.min(0) - 5) or np.any(
                np.minimum(a, b) > v.max(0) + 5
            ):
                continue
            e = b - a
            vec = v - a
            t = np.clip(np.sum(vec * e, axis=1) / (e @ e), 0, 1)
            d = np.linalg.norm(vec - t[:, None] * e, axis=1)
            w *= ramp((d - (3.55 if name == "spine" else 3.37)) / 1.5)
    if k == "chest":
        w *= ramp((v[:, 2] - 214) / 4) * ramp((249 - v[:, 2]) / 6)
    if k == "pelvis":
        w *= ramp((211 - v[:, 2]) / 4) * ramp((v[:, 2] - 182) / 5)
    if k.endswith("thigh"):
        w *= ramp((168 - v[:, 2]) / 10)
    if k.endswith("shin"):
        w *= ramp((95 - v[:, 2]) / 16)
    if k.endswith("foot"):
        w *= ramp((16 - v[:, 2]) / 5) * ramp(v[:, 2] / 3)
    return w[:, None]


def refine(parts, cam, angles):
    surfaces = {k: m.copy() for k, m in parts.items()}
    weights = {k: guard(k, m.vertices) for k, m in parts.items()}
    hist = []
    for sigma in [10, 8, 7, 6, 5, 5, 4, 4, 4, 4, 4, 4]:
        m = posed(surfaces, angles)
        z = cast(m, cam)
        hist.append(iou(z > 0))
        print(hist[-1], flush=True)
        if len(hist) == 1 or hist[-1] > max(hist[:-1]):
            best = {k: m.vertices.copy() for k, m in surfaces.items()}
        if len(hist) > 4 and hist[-1] - hist[-3] < 0.0005:
            break
        f = field(z > 0, sigma)
        f[395:465, 270:325] = 0
        for k, m in surfaces.items():
            w = weights[k]
            if not w.any():
                continue
            T = pose(k, angles)
            v = parts[k].vertices
            world = tm.transform_points(m.vertices, T)
            delta = sample(f, project(world, cam)) @ matrix(cam)[:2] @ T[:3, :3]
            d = m.vertices - v + 0.72 * delta * w * view(world, cam)[:, 2:] / cam[3]
            d = fair(v, d, 2.25 if k.endswith("shin") else 1.35)
            limit = 1.6 if k.endswith(("forearm", "upper_arm", "foot")) else 2.2
            m.vertices = v + d * np.minimum(
                1, limit / (1e-6 + np.linalg.norm(d, axis=1))
            )[:, None] * ramp(w / 0.56)
    for k, m in surfaces.items():
        if not weights[k].any():
            continue
        shape = bake(parts[k], [("Exterior correction", best[k])])
        shape.export(out / (k + ".stl"))
    (out / "finish.json").write_text(json.dumps(hist, indent=2) + "\n")


if __name__ == "__main__":
    refine(
        {f.stem: tm.load_mesh(f) for f in sorted(out.glob("*.stl"))},
        np.load("scratch/cam.npy"),
        np.load("scratch/pose.npy"),
    )
