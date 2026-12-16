"""Fit and cut the higher-detail, independently generated TripoSG head."""

import json

import cv2
import numpy as np
import trimesh as tm

from v3.build import fair, photo_detail
from v3.keys import bake
from v3.metric import cast, field, iou, matrix, out, project, sample, target, view
from v3.register import ramp
from v3.sculpt import cap, j


def smooth_scan(m):
    from scipy.ndimage import binary_fill_holes, gaussian_filter
    from skimage.measure import marching_cubes

    # Fill the broken stalk at the neck, then filter the prediction on a
    # uniform volume before any socket, registration or magnet cuts.
    step = 0.20
    origin = np.array([-23.0, -25.0, 246.0])
    shape = (230, 245, 285)
    x, y, z = np.ogrid[: shape[0], : shape[1], : shape[2]]
    xx, yy, zz = x * step + origin[0], y * step + origin[1], z * step + origin[2]
    grid = np.stack(np.meshgrid(xx.ravel(), yy.ravel(), indexing="ij"), -1).reshape(
        -1, 2
    )
    rays = np.c_[grid, np.full(len(grid), origin[2])]
    pts, ids, _ = m.ray.intersects_location(rays, np.broadcast_to(j.Z, rays.shape))
    hits = np.zeros(shape, "uint8")
    np.add.at(
        hits,
        (
            ids // shape[1],
            ids % shape[1],
            np.ceil((pts[:, 2] - origin[2]) / step).astype(int),
        ),
        1,
    )
    filled = np.bitwise_xor.accumulate(hits, axis=2) % 2
    filled[:, :, -1] = 0
    core = (xx / 7.1) ** 2 + ((yy - 1.55) / 6.95) ** 2 + ((zz - 262.2) / 6.45) ** 2 <= 1
    filled = binary_fill_holes(filled | core)
    volume = gaussian_filter(filled.astype("f"), 2.3)
    points, faces, *_ = marching_cubes(volume, 0.5, allow_degenerate=False)
    surface = tm.Trimesh(points * step + origin, faces)
    if surface.volume < 0:
        surface.invert()
    solid = max(j.solid(surface).decompose(), key=lambda r: r.volume())
    assert solid.volume() > 0
    result = j.mesh(solid.simplify(0.012))
    result.vertices[:, 2] += 300 - result.bounds[1, 2]
    return result


def make_head(cam):
    base = tm.load_mesh(out / "portrait.ply")
    m = base.copy()
    history = []
    v = base.vertices.copy()
    weight = ramp((np.linalg.norm(v - j.neck, axis=1) - 6) / 4)
    dist = cv2.distanceTransform(target.astype("uint8"), cv2.DIST_L2, 5)
    weight *= ramp((12 - sample(dist, project(v, cam)).ravel()) / 9)
    for sigma in [9, 7, 6, 5, 4, 4, 3, 3, 3, 3]:
        mask = cast(m, cam) > 0
        mask[218:] = target[218:]
        score = iou(mask[:216], target[:216])
        if not history or score > max(history):
            best = m.vertices.copy()
        history.append(score)
        if len(history) >= 5 and max(history[-2:]) - history[-3] < 0.0003:
            break
        f = field(mask, sigma)
        delta = sample(f, project(m.vertices, cam)) @ matrix(cam)[:2]
        d = m.vertices - v + 0.8 * delta * view(m.vertices, cam)[:, 2:] / cam[3]
        x = v + fair(v, d, 1.1) * weight[:, None]
        x[:, 2] += (300 - x[:, 2].max()) * ramp((x[:, 2] - 287) / 10)
        m.vertices = x
    print(history, flush=True)
    (out / "head_fit.json").write_text(json.dumps(history, indent=2) + "\n")
    head = bake(base, [("Fitted head", best)])
    head = smooth_scan(head)
    head = j.mesh(j.solid(head).refine(2))
    detail = photo_detail(head, cam)
    # Keep the broad forms from the higher resolution prediction while
    # restoring image detail in the lips, ear and lower lids.
    _, v = project(head.vertices, cam).T
    strength = 0.52 + 0.20 * ramp((169 - v) / 4) + 0.68 * ramp((v - 190) / 5)
    head = bake(
        head,
        [
            (
                "Photo detail",
                head.vertices + strength[:, None] * (detail - head.vertices),
            )
        ],
    )
    for k, s in cap(j.mesh(j.solid(head).simplify(0.007))).items():
        print(k, s.volume(), s.status(), len(s.decompose()), flush=True)
        result = j.mesh(max(s.decompose(), key=lambda a: a.volume()))
        assert result.is_volume and result.body_count == 1
        result.export(out / (k + ".stl"))


if __name__ == "__main__":
    make_head(np.load("scratch/cam.npy"))
