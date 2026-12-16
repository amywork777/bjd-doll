"""Segment generated scalp and sample radial profiles for a printable joint topology."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from v2 import model as j
from v3.metric import invert, out, project, view


def candidate(seed, n=512):
    name = f"{seed}-{n}.ply"
    new = Path("scratch/sg") / name
    return new if new.exists() else out / "candidates" / name


def source(seed):
    m = tm.load_mesh(candidate(seed), process=False)
    m.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation(-m.bounds.mean(0))
    m.apply_scale(300 / m.extents[2])
    m.apply_translation([0, 0, 150])
    if m.volume < 0:
        m.invert()
    m.metadata["seed"] = seed
    return m


def generated_head(raw, cam):
    # The narrowest neck below the jaw sets a reproducible extraction plane.
    v = raw.vertices
    cuts = np.arange(247, 265, 0.5)

    def width(h):
        part = v[np.abs(v[:, 2] - h) < 0.45]
        return np.ptp(part[:, 0]) + 0.15 * np.ptp(part[:, 1])

    n = cuts[np.argmin([width(h) for h in cuts])]
    ring = v[np.abs(v[:, 2] - n) < 0.6]
    center = (ring.min(0) + ring.max(0)) * 0.5
    center[2] = n
    print("neck", center, flush=True)
    s = j.solid(raw)
    assert s.volume() > 0, s.status()
    s = max(j.clip(s, center, j.Z).decompose(), key=lambda p: p.volume())
    # Reproject the measured head into the joint carrier's camera. Keep
    # camera-space depth differences from the original 3D prediction.
    source_cam = np.array(
        json.loads((out / f"raw_{raw.metadata['seed']}.json").read_text())["camera"]
    )
    m = j.mesh(s.simplify(0.018))
    tm.smoothing.filter_taubin(m, iterations=6)
    v = m.vertices
    depth = (
        view(v, source_cam)[:, 2]
        - view(center[None], source_cam)[0, 2]
        + view(j.neck[None], cam)[0, 2]
    )
    x = invert(project(v, source_cam), depth, cam)
    x[:, 2] += 300 - x[:, 2].max()
    m.vertices = x
    return m


def profiles(raw, name):
    # Mapping from v2 bearing centres to corresponding skeleton stations in the scan.
    # Local axes are interpolated through the middle of each anatomical section.
    # The last 3 values of each row are (height,x,y) in the generated surface.
    stations = {
        "shin": [
            [27, 17.8, 0, 27, 20, -3],
            [54, 17.5, 0.3, 57, 20, -2],
            [79, 17.2, 1.5, 84, 20, 1],
            [101, 15, -1, 107, 18, -4],
        ],
        "thigh": [
            [109, 15, -1, 113, 18, -4],
            [135, 13.6, -0.5, 139, 16, -2],
            [157, 12, 0, 158, 15, 0],
            [175, 11, 0, 172, 12, 1],
        ],
        "upper_arm": [
            [201, 24.6, 1, 202, 25, 3],
            [218, 21.64, 1, 218, 21, 3],
            [231, 18, 1, 232, 19, 3],
        ],
        "forearm": [
            [160, 35, -1, 162, 38, -3],
            [179, 29.6, 0, 181, 31, 0],
            [194, 24.6, 1, 196, 27, 1],
        ],
        "pelvis": [
            [174, 0, 0, 176, 0, 1],
            [192, 0, 0, 196, 0, -2],
            [200, 0, 0, 204, 0, -3],
            [213, 0, 0, 216, 0, -3],
        ],
        "chest": [
            [213, 0, 0, 216, 0, -3],
            [220, 0, 0, 223, 0, -2],
            [233, 0, 1, 234, 0, 1],
            [243, 0, 0.5, 244, 0, 1],
            [255, 0, 0, 251, 0, 0],
        ],
    }
    rows = np.array(stations[name])
    frame = PchipInterpolator(rows[:, 0], rows[:, 1:])
    z = np.arange(rows[0, 0], rows[-1, 0] + 0.5, 0.5)
    theta = np.arange(160) * 2 * np.pi / 160
    d = np.tile(np.stack([np.cos(theta), np.sin(theta), theta * 0], 1), (len(z), 1))
    _, _, h, x, y = frame(z).T
    o = np.repeat(np.c_[x, y, h], 160, axis=0)
    central = raw.vertices[
        (raw.vertices[:, 2] > 198)
        & (raw.vertices[:, 2] < 212)
        & (np.abs(raw.vertices[:, 0]) < 13)
    ]
    o[:, 0] += np.median(central[:, 0])
    loc, idx, _ = raw.ray.intersects_location(o, d, multiple_hits=False)
    dist = np.full(len(o), 0.0)
    dist[idx] = np.linalg.norm(loc - o[idx], axis=1)
    table = gaussian_filter(
        dist.reshape(len(z), 160), [1.6, 1.9], mode=["nearest", "wrap"]
    )

    def wrap(v):
        from scipy.ndimage import map_coordinates

        h = v[:, 2]
        center = frame(np.clip(h, z[0], z[-1]))[:, :2]
        xy = v[:, :2] - center
        r = np.linalg.norm(xy, axis=1)
        angle = np.arctan2(xy[:, 1], xy[:, 0]) % (2 * np.pi)
        profile = map_coordinates(
            np.pad(table, ((0, 0), (1, 1)), mode="wrap"),
            [(h - z[0]) * 2, 1 + angle * 160 / (2 * np.pi)],
            order=1,
            mode="nearest",
        )
        displacement = (
            xy / np.maximum(0.01, r[:, None]) * np.clip(profile - r, -2.5, 2.5)[:, None]
        )
        return np.c_[displacement, np.zeros(len(v))]

    return wrap


def cap(m):
    # A removable posterior plug, accessible from behind. Both mating
    # lands and the cylindrical register are normal to the extraction axis.
    h = j.solid(m)
    neck = j.neck
    h = j.clip(h + j.ball(neck, 6.68, 96), neck + 0.06 * j.Z, j.Z - 0.36 * j.Y)
    h = h - j.ball(neck, 4.72, 96) - j.bore([neck - 6 * j.Z, neck + 22 * j.Z], 2.5)
    p = np.array([0.0, 9.2, 281.0])
    axis = np.array([0.0, 1.0, 0.0])
    cap = j.clip(h, p + 0.17 * axis, axis)
    h = j.clip(h, p, -axis)
    h -= j.clip(j.oval(p - 9 * axis, [12.15, 12.55, 13]), p - 3.6 * axis, -axis)
    h -= j.rod(p - 9 * axis, p + axis, 9.45, 128)
    cap += j.rod(p - 2.36 * axis, p + 2 * axis, 9.13, 128)
    cap -= j.rod(p - 4 * axis, p + 3 * axis, 7.1, 128) + j.oval(
        p + axis, [7.2, 4.2, 7.2]
    )
    for sign in [-1, 1]:
        c = p + sign * 11.42 * j.X
        h -= j.rod(c - 1.29 * axis, c + axis, 1.13)
        cap -= j.rod(c, c + 1.46 * axis, 1.13)
    return {"head": h, "headcap": cap}
