"""Fit an independent TripoSG prediction conditioned on a crop of the original."""

import hashlib
import json
import shutil

import cv2
import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation

from v2 import model as j
from v3.metric import cast, out, score_mesh
from v3.sculpt import candidate


def place(m, params):
    yaw, pitch, roll, sx, sz, dx, dy = params
    mat = Rotation.from_euler("xyz", [pitch, roll, yaw], degrees=True).as_matrix()
    v = m.vertices @ mat.T
    v *= np.array([sx, sx, sz])
    v += np.array([dx, dy, 300 - v[:, 2].max()])
    return tm.Trimesh(v, m.faces, process=False)


def prepare():
    path = candidate(311, 256)
    dest = out / "candidates" / path.name
    if path != dest:
        shutil.copyfile(path, dest)
    raw = tm.load_mesh(path)
    raw.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    raw.apply_translation(-raw.bounds.mean(0))
    raw.apply_scale(51 / raw.extents[2])
    print(raw.bounds, raw.is_volume, flush=True)
    solid = max(j.solid(raw).decompose(), key=lambda s: s.volume())
    assert solid.volume() > 0
    m = j.mesh(solid.simplify(0.028))
    tm.smoothing.filter_taubin(m, iterations=4)
    return m


def optimize(cam):
    m = prepare()
    proxy = j.mesh(j.solid(m).simplify(0.14))

    def evaluate(params):
        score = score_mesh(place(proxy, params), cam)
        return score["face_iou"] - 0.022 * score["mean_px"]

    best = -1.0
    for a in range(-18, 24, 6):
        for b in range(-18, 21, 6):
            params = np.array([a, b, 0.0, 1.0, 1.0, 0.0, 0.0])
            s = evaluate(params)
            if s > best:
                best = s
                par = params
    for rate in [1, 0.5, 0.25]:
        for i, d in enumerate([4, 4, 3, 0.035, 0.025, 0.7, 1.1]):
            trial = par.copy()
            for step in [-2, -1, 1, 2]:
                t = trial.copy()
                t[i] += step * rate * d
                s = evaluate(t)
                if s > best:
                    best = s
                    par = t
        print("portrait", best, par, flush=True)
    result = place(m, par)
    _, im = cast(result, cam, shade=True)
    cv2.imwrite(
        str(out / "portrait.png"), cv2.resize(im[75:225, 230:365], None, fx=4, fy=4)
    )
    metrics = score_mesh(result, cam)
    metrics.pop("iou")
    record = dict(
        model="VAST-AI/TripoSG",
        seed=311,
        resolution=256,
        sha256=hashlib.sha256(candidate(311, 256).read_bytes()).hexdigest(),
        pose=par.tolist(),
        **metrics,
    )
    print(record, flush=True)
    (out / "portrait.json").write_text(json.dumps(record, indent=2) + "\n")
    result.export(out / "portrait.ply")
    return result


if __name__ == "__main__":
    optimize(np.load("scratch/cam.npy"))
