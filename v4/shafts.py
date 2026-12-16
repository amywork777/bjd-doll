"""Axial cross-section lattice. Fit the smooth shell before cutting any ports."""

import sys

import numpy as np
import trimesh as tm
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from v2 import model as j
from v3.keys import bake
from v3.metric import cast, matrix, project
from v3.register import ramp
from v4.check import routes
from v4.measure import angles, cam, out, pose, profile, ref
from v4.offset import offset


def axial(key, m):
    _side, bone = key.split("_", 1)
    mat = pose(key, angles)
    v = m.vertices.copy()
    z = v[:, 2]
    # Each ring is one control row. Modify its projected centre and transverse radius.
    h, ind = np.unique(z, return_inverse=True)
    centers = np.column_stack(
        [np.bincount(ind, weights=v[:, i]) / np.bincount(ind) for i in range(3)]
    )
    actual = v + offset(key, v)
    axis = centers + offset(key, centers)
    q = project(tm.transform_points(axis, mat), cam)
    right = matrix(cam)[0] @ mat[:3, :3]
    right[2] = 0
    right /= np.linalg.norm(right)
    target = profile(ref[key])
    y = np.arange(len(target)) + 0.5
    a, b = target.T
    low, high = np.interp(q[:, 1], y, a), np.interp(q[:, 1], y, b)
    # At the hidden shoulder only the outside of the arm is visible.
    lo, hi, blend, limit = {
        "upper_arm": (207.6, 225, 5, 1.45),
        "forearm": (164, 190, 4.2, 1.4),
        "thigh": (114, 165, 7, 1.9),
        "shin": (31, 95, 7, 2.25),
    }[bone]
    fade = ramp((h - lo) / blend) * ramp((hi - h) / blend)
    if key == "right_upper_arm":
        fade = ramp((h - lo) / blend)
        limit = 3.1
    if key == "left_upper_arm":
        fade = ramp((h - 204) / 5) * ramp((hi - h) / blend)
    u = actual.copy()
    if bone == "forearm":
        # Preserve the socket lip, blending the narrow wrist into the brachioradialis.
        r = np.linalg.norm((v - centers[ind])[:, :2], axis=1)
        widths = PchipInterpolator(
            [159.6, 161, 163, 166, 170, 175, 182, 189, 192, 195],
            [4.68, 4.65, 4.19, 3.61, 3.34, 3.84, 4.87, 5.2, 5.08, 5.13],
        )(z)
        u = actual + (v - centers[ind]) * (widths / r - 1)[:, None]
    for iteration in range(5):
        depth = cast(
            tm.Trimesh(tm.transform_points(u, mat), m.faces, process=False), cam
        )
        edges = profile(depth > 0)
        left, right_edge = [np.interp(q[:, 1], y, t) for t in edges.T]
        dl = low - left
        dr = high - right_edge
        if key == "right_upper_arm":
            dl = dl * ramp((q[:, 1] - 304) / 12)
        smooth = lambda x: gaussian_filter1d(
            np.clip(x, -4, 4), 3.0 / np.median(np.diff(h))
        )
        shift = smooth((dr + dl) * 0.5) / 2.58
        size = smooth((dr - dl) * 0.5) / 2.58
        lateral = (u - axis[ind]) @ right
        radius = np.maximum((right_edge - left) / 5.16, 1.5)
        delta = shift[ind] + size[ind] * lateral / radius[ind]
        if key == "right_upper_arm":
            # Keep the inside shoulder edge stationary while tapering the visible deltoid.
            delta *= 1 - ramp((z - 209) / 9) * (1 - ramp((lateral + 1) / 3))
        u += right * 0.8 * (delta * fade[ind])[:, None]
        # Keep enough material on both sides of the 3 mm cord route.
        d = u - actual
        d *= np.minimum(1, limit / (np.linalg.norm(d, axis=1) + 1e-6))[:, None]
        u = actual + d
        r = u - axis[ind]
        minradius = 3.08 if bone == "forearm" else 3.5
        if key == "right_upper_arm":
            minradius = 3.0 * ramp((233 - z) / 6)
        short = np.maximum(0, minradius - np.linalg.norm(r, axis=1)) * fade[ind]
        u += r * (short / (1.0e-6 + np.linalg.norm(r, axis=1)))[:, None]
    # The far arm is seen behind the torso. Slim its inner edge below the ball.
    if key == "right_upper_arm":
        u += (
            right
            * (
                1.05
                * ramp((z - 211) / 6)
                * ramp((227 - z) / 5)
                * ramp((-(u - axis[ind]) @ right) / 3)
            )[:, None]
        )
    if key == "right_shin":
        u -= (
            right
            * (
                0.77
                * ramp((z - 57) / 10)
                * ramp((88 - z) / 10)
                * ramp(((u - axis[ind]) @ right) / 4)
            )[:, None]
        )
    # Reorder the manifold vertices by azimuth before smoothing along the shaft.
    # Lock both bearing zones and keep each original transverse plane.
    x, y, _ = (v - centers[ind]).T
    azimuth = (np.arctan2(x, -y) + 0.025) % (2 * np.pi)
    order = np.lexsort((azimuth, ind)).reshape(len(h), -1)
    assert np.all(ind[order] == np.arange(len(h))[:, None])
    rows = u[order, :2]
    avg = gaussian_filter1d(rows, 1.95 / np.median(np.diff(h)), axis=0)
    start, stop = {
        "upper_arm": (206, 226),
        "forearm": (163, 191),
        "shin": (33, 95),
        "thigh": (114, 165),
    }[bone]
    u[order, :2] += (avg - rows) * (ramp((h - start) / 3) * ramp((stop - h) / 3))[
        :, None, None
    ]
    return bake(m, [("Width and taper", u - offset(key, v))])


def generate(side):
    mirror = np.array([-1, 1, 1]) if side == "left" else np.ones(3)

    def wrap(name, s):
        m = j.mesh(s)
        m.vertices *= mirror
        m = axial(side + "_" + name, m)
        m.vertices *= mirror
        return j.solid(m)

    def emit(name, s):
        key = side + "_" + name
        m = j.mesh(s.mirror(j.X) if side == "left" else s)
        v = m.vertices.copy()
        m.vertices = v + offset(key, v)
        if name in ["elbow", "knee"]:
            mid = j.elbow if name == "elbow" else j.knee
            radius = 3 if name == "elbow" else 3.64
            p = v - mid * mirror
            # Round off the double-link belt while leaving the balls and exit slots fixed.
            w = ramp((np.linalg.norm(p[:, :2], axis=1) - radius - 0.1) / 1.3)
            w *= ramp((1 - abs(p[:, 2]) / (3.6 if name == "elbow" else 4.4)) * 1.8)
            m.vertices[:, :2] -= p[:, :2] * (w * 0.092)[:, None]
        else:
            arm = name in ("upper_arm", "forearm")
            path = dict(routes())[side + ("_arm" if arm else "_leg")]
            line = {
                "upper_arm": path[5:10],
                "forearm": path[1:5],
                "shin": path[1:4],
                "thigh": path[5:9],
            }[name]
            m = j.mesh(j.solid(m) - j.bore(line, 1.564))
        print(key, m.is_volume, m.body_count, flush=True)
        assert m.is_volume and m.body_count == 1
        m.export(out / (key + ".stl"))

    j.arms(wrap, emit)
    j.legs(wrap, emit)


if __name__ == "__main__":
    for side in sys.argv[1:] or ["left", "right"]:
        generate(side)
