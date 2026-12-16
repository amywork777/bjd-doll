"""Bake shape keys on uncut surfaces before mechanical booleans."""

import sys

import cv2
import numpy as np
import trimesh as tm
from scipy.ndimage import gaussian_filter, map_coordinates

from v3.check import routes
from v3.frames import posed
from v3.keys import bake
from v3.metric import (
    border,
    cast,
    matrix,
    out,
    photo,
    project,
    sample,
    score_mesh,
    target,
)
from v3.offset import offset
from v3.register import ramp, shift, weight
from v3.sculpt import cap, generated_head, j, profiles, source


def fair(v, delta, width):
    # A regular 3-D control grid keeps one view's pixel-scale forces smooth in depth.
    coord = (v - v.min(0)) / 0.68 + 3
    idx = np.rint(coord).astype(int)
    grid = np.zeros((*np.max(idx, axis=0) + 4, 4), "f")
    np.add.at(grid, tuple(idx.T), np.c_[delta, np.ones(len(v))])
    g = gaussian_filter(grid, (width / 0.68,) * 3 + (0,))
    return np.column_stack(
        [
            map_coordinates(g[..., i] / (g[..., 3] + 1.0e-6), coord.T, order=3)
            for i in range(3)
        ]
    )


def photo_detail(head, cam):
    # Band-limited luminance relief on the generated front surface.
    v = head.vertices
    uv = project(v, cam)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype("f")
    high = cv2.GaussianBlur(gray, (0, 0), 0.95) - cv2.GaussianBlur(gray, (0, 0), 2.45)
    x, y = uv.T
    gate = ramp((155 - y) * -0.33) * ramp((207 - y) / 4) * ramp((-v[:, 1] - 8) / 6)
    # Limit relief in the near ear to surfaces facing the camera.
    ear = ramp((268 - x) / 5) * ramp((y - 151) / 5) * ramp((181 - y) / 5)
    ear *= ramp((-(head.vertex_normals @ matrix(cam)[2]) - 0.2) / 0.55)
    gate = np.maximum(gate, ear)
    gate *= ramp(
        (
            sample(
                cv2.distanceTransform(target.astype("uint8"), cv2.DIST_L2, 5), uv
            ).ravel()
            - 2
        )
        / 4
    )
    d = gate * np.clip(sample(high, uv).ravel() * 0.042, -0.58, 0.62)
    return v + head.vertex_normals * d[:, None]


def palm(k):
    # Rotate the digit fan about the anchor while preserving the wrist seat.
    sign = -1 if k.startswith("left") else 1
    mirror = [sign, 1, 1]
    twist, bend = (-19, -17) if sign == -1 else (15, -19)
    axis = (j.hand_pin - j.wrist) * mirror
    rotate = tm.transformations.rotation_matrix
    return rotate(np.radians(bend), j.Y, j.hand_pin * mirror) @ rotate(
        np.radians(twist), axis, j.wrist * mirror
    )


def construct(seed, cam, angles, fields):
    raw = source(seed)

    def apply(k, m, wrap=None):
        v = m.vertices
        w = weight(k, v)
        if k.endswith("hand"):
            # Keep material around the transverse anchor hole after rotating the palm.
            t = ramp((v[:, 2] - 147) / 5) * ramp((161 - v[:, 2]) / 4)
            v[:, 1] += 0.24 * t * (v[:, 1] - j.hand_pin[1])
            return m.apply_transform(palm(k))
        active = fields[:4] if k == "head" else fields[:10]
        x = shift(k, v, cam, angles, active, wrap, w, True) - offset(k, v)
        delta = x - v
        width = 2.25
        if k == "head":
            width = 1.8
        if k.endswith("shin"):
            width = 3.0

        delta = fair(v, delta, width)
        length = np.linalg.norm(delta, axis=1)
        limit = 1.28 if k in ("chest", "pelvis") else 1.55
        if k.endswith("foot"):
            limit = 1.35
        if k == "head":
            limit = 2.6
        if k.endswith("forearm"):
            limit = 1.0
        if k.endswith("shin"):
            w *= ramp((96 - v[:, 2]) / 17)[:, None]
        if k.endswith("upper_arm"):
            w *= ramp((224 - v[:, 2]) / 10)[:, None]
        if k == "chest":
            for sign in [-1, 1]:
                w *= ramp(
                    (np.linalg.norm(v - j.shoulder * [sign, 1, 1], axis=1) - 8.8) / 3
                )[:, None]
        if k.endswith("thigh"):
            w *= ramp((v[:, 2] - 114.25) / 5)[:, None]
        x = v + delta * np.minimum(1, limit / (length + 0.001))[:, None] * ramp(
            w / 0.73
        )
        if k == "head":
            x[:, 2] += (300 - x[:, 2].max()) * ramp((x[:, 2] - 288) / 9)
        if k.endswith("foot"):
            x[:, 2] -= x[:, 2].min() * ramp((12 - v[:, 2]) / 8)
        return bake(m, [("Registered shell", x)])

    def save(k, s):
        assert s.volume() > 0, (k, s.status())
        m = j.mesh(max(s.decompose(), key=lambda a: a.volume()))
        v = m.vertices
        m.vertices = v + offset(k, v)
        if k == "right_forearm":
            path = dict(routes())["right_arm"]
            m = j.mesh((j.solid(m) - j.bore(path[1:5], 1.576)).simplify(0.002))
        if k == "right_hand":
            path = dict(routes())["right_arm"]
            m = j.mesh(
                (j.solid(m) - j.tendon(path[1], path[2], path[0])).simplify(0.002)
            )
        print(k, m.is_volume, m.body_count, flush=True)
        m.export(out / (k + ".stl"))

    head = apply("head", generated_head(raw, cam))
    head = j.mesh(j.solid(head).refine(3))
    head = bake(head, [("Photographic relief", photo_detail(head, cam))])
    for k, s in cap(j.mesh(j.solid(head).simplify(0.008))).items():
        save(k, s)
    wraps = {
        k: profiles(raw, k)
        for k in ("shin", "thigh", "upper_arm", "forearm", "chest", "pelvis")
    }
    for prefix in ["", "left_", "right_"]:
        mirror = np.array([-1, 1, 1]) if prefix == "left_" else np.ones(3)

        def wrap(name, s, mirror=mirror, prefix=prefix):
            m = j.mesh(s)
            m.vertices *= mirror
            m = apply(prefix + name, m, wraps.get(name))
            m.vertices *= mirror
            return j.solid(m)

        def emit(name, s, prefix=prefix):
            save(prefix + name, s.mirror(j.X) if prefix == "left_" else s)

        if not prefix:
            j.torso(wrap, save)
        else:
            for fn in [j.arms, j.legs, j.feet]:
                fn(wrap, emit)
            direction = palm(prefix + "hand")[:3, 0] * mirror
            j.hands(wrap, emit, direction)
    parts = {p.stem: tm.load_mesh(p) for p in out.glob("*.stl")}
    assembly = posed(parts, angles)
    print(score_mesh(assembly, cam))
    _z, im = cast(assembly, cam, shade=True)
    cv2.imwrite("scratch/assembly.png", im)
    im[border(target)] = [0, 255, 0]
    cv2.imwrite("scratch/diff.png", im)


if __name__ == "__main__":
    construct(
        int(sys.argv[1]),
        np.load("scratch/cam.npy"),
        np.load("scratch/pose.npy"),
        np.load("scratch/fields.npz")["fields"],
    )
