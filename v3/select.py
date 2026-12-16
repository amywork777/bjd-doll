"""Fit pinhole camera per raw mesh before any vertex edits."""

import hashlib
import json
import shutil
import sys

import cv2
import numpy as np
import trimesh as tm

from v3.metric import (
    cast,
    iou,
    out,
    score_mesh,
    solve,
    target,
)
from v3.sculpt import candidate


def align(seed, n=512):
    src = candidate(seed, n)
    if n == 512:
        dest = out / "candidates" / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src != dest:
            shutil.copyfile(src, dest)
    m = tm.load_mesh(src)
    if m.extents.argmax() == 1:
        m.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation(-m.bounds.mean(0))
    m.apply_scale(300 / m.extents[2])
    m.apply_translation([0, 0, 150])
    candidates = []
    for angle in range(-60, 61, 15):
        init = [angle, 9, 0, 3600, 2.59, 297, 476]
        s = iou(cast(m, init, 4) > 0, target[::4, ::4])
        candidates.append((s, init))
    best = -1
    for s, init in sorted(candidates, reverse=True)[:2]:
        v, c = solve(m, init)
        if v > best:
            best, cam = v, c
    _z, im = cast(m, cam, shade=True)
    cv2.imwrite(str(out / f"raw_{seed}.png"), im)
    record = dict(
        model="VAST-AI/TripoSG",
        sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        seed=seed,
        resolution=n,
        camera=cam.tolist(),
        **score_mesh(m, cam),
    )
    print(record, flush=True)
    (out / f"raw_{seed}.json").write_text(json.dumps(record, indent=2))
    return m, cam, record


if __name__ == "__main__":
    for s in sys.argv[1:]:
        align(int(s))
