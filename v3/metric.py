"""Pixel-centre perspective rays and silhouette registration at original resolution."""

from pathlib import Path

import cv2
import numpy as np
import trimesh as tm
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

out = Path("out/v3")
target = cv2.imread(str(out / "target.png"), 0) > 127
photo = cv2.imread("doll_reference.png")
H, W = target.shape
C = np.array([W, H]) * 0.5
pixels = np.stack(np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5), -1)


def iou(a, b=target):
    return float((a & b).sum() / (a | b).sum())


def border(m):
    a = m.astype("uint8")
    return m & (cv2.erode(a, np.ones((3, 3), np.uint8)) == 0)


def matrix(cam):
    yaw, pitch, roll = cam[:3]
    return Rotation.from_euler("zxz", [yaw, 90 + pitch, roll], degrees=True).as_matrix()


def view(v, cam):
    # XYZ world with Z up and -Y front, centred at height 150.
    _yaw, _pitch, _roll, f, scale, x, y = cam
    d = f / scale
    return (v - [0, 0, 150]) @ matrix(cam).T + np.r_[(np.array([x, y]) - C) / scale, d]


def project(v, cam):
    p = view(v, cam)
    return p[:, :2] * cam[3] / p[:, 2:] + C


def invert(uv, depth, cam):
    return (
        np.column_stack(((uv - C) / cam[3] * depth[:, None], depth))
        - view(np.zeros((1, 3)), cam)
    ) @ matrix(cam)


def cast(m, cam, step=1, shade=False):
    # Only cast through the tight projected bounding box.
    uv = project(m.vertices, cam)
    lo, hi = uv.min(0) - 1, uv.max(0) + 1
    p = pixels[::step, ::step]
    ij = np.where(
        (p[:, :, 0] > lo[0])
        & (p[:, :, 0] < hi[0])
        & (p[:, :, 1] > lo[1])
        & (p[:, :, 1] < hi[1])
    )
    d = np.column_stack(((p[ij] - C) / cam[3], np.ones(len(ij[0])))) @ matrix(cam)
    origin = invert(C[None], np.zeros(1), cam)[0]
    t = m.ray.intersects_first(np.broadcast_to(origin, d.shape), d)
    hit = t >= 0
    ids = t[hit]
    at = tuple(x[hit] for x in ij)
    normals = m.face_normals[ids]
    dist = np.einsum(
        "ij,ij->i", m.vertices[m.faces[ids, 0]] - origin, normals
    ) / np.einsum("ij,ij->i", d[hit], normals)
    depth = np.zeros(p.shape[:2], np.float32)
    depth[at] = dist
    if not shade:
        return depth
    pts = origin + dist[:, None] * d[hit]
    bary = tm.triangles.points_to_barycentric(m.triangles[ids], pts)
    n = (m.vertex_normals[m.faces[ids]] * bary[:, :, None]).sum(axis=1) @ matrix(cam).T
    lum = np.clip(
        0.33
        + 0.58 * np.maximum(n @ np.array([0.45, -0.62, -0.64]), 0)
        + 0.12 * np.maximum(-n[:, 2], 0),
        0,
        1,
    )
    image = np.full((*depth.shape, 3), 182, np.uint8)
    image[at] = np.clip(lum[:, None] * [95, 139, 207], 0, 255)
    return depth, image


def solve(m, start):
    best = (-1, None)
    cam = np.array(start, dtype=float)
    for step in [3] * 7 + [2] * 5 + [1] * 5:
        z = cast(m, cam, step)
        ref = target[::step, ::step]
        score = iou(z > 0, ref)
        if step == 1 and score > best[0]:
            best = score, cam.copy()
        b = border(z > 0)
        uv = pixels[::step, ::step][b]
        xyz = invert(uv, z[b], cam)
        goal = pixels[::step, ::step][border(ref)]
        ab = cKDTree(goal).query(uv)[1]
        ba = cKDTree(uv).query(goal)[1]
        v = np.vstack([xyz, xyz[ba]])
        g = np.vstack([goal[ab], goal])

        def err(c, v=v, g=g):
            return (project(v, c) - g).ravel()

        cam = least_squares(
            err,
            cam,
            x_scale="jac",
            loss="soft_l1",
            f_scale=4,
            bounds=(
                [start[0] - 38, 5, -12, 1100, 2.15, 255, 420],
                [start[0] + 38, 40, 12, 9500, 3, 340, 530],
            ),
        ).x
    return best


def load(folder):
    return tm.util.concatenate(
        [tm.load_mesh(p) for p in sorted(Path(folder).glob("*.stl"))]
    )


if __name__ == "__main__":
    m = load("out/v2")
    score, cam = solve(m, [28, 14, 0, 3700, 2.6, 297, 475])
    print(score, cam)
    z, im = cast(m, cam, shade=True)
    im[border(target)] = [0, 255, 0]
    cv2.imwrite("scratch/v2edge.png", im)
    np.save("scratch/cam.npy", cam)

# Pixel coordinates marked on the original, independent of the mesh.
features = {
    "near upper lid": [
        (278, 160),
        (283, 162),
        (290, 161),
        (297, 161),
        (302, 163),
        (306, 168),
        (309, 176),
    ],
    "near lower lid": [(286, 168), (292, 172), (300, 174), (307, 176)],
    "far eye": [(345, 156), (340, 160), (335, 164), (331, 172), (338, 170)],
    "nose": [(321, 188), (325, 187), (328, 186), (324, 191)],
    "lips": [(312, 197), (316, 199), (320, 199), (324, 199), (328, 197), (322, 203)],
    "ear": [(255, 154), (248, 158), (249, 165), (252, 171), (258, 177), (264, 179)],
    "cheek": [(344, 169), (345, 177), (343, 184), (339, 190)],
    "jaw": [
        (269, 184),
        (276, 193),
        (285, 201),
        (303, 211),
        (317, 214),
        (325, 210),
        (334, 198),
    ],
}


def edge_score(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray, (5, 5), 0.9)
    edges = cv2.Canny(g, 21, 45, L2gradient=True)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return {
        k: round(float(np.mean([min(dist[y, x], 12) for x, y in pts])), 3)
        for k, pts in features.items()
    }


def score_mesh(m, cam):
    z, im = cast(m, cam, shade=True)
    s = edge_score(im)
    return {
        "iou": iou(z > 0),
        "face_iou": iou(z[85:216, 240:352] > 0, target[85:216, 240:352]),
        "edge_px": s,
        "mean_px": np.mean(list(s.values())),
    }


def field(mask, sigma):
    # Symmetric closest-contour forces splatted onto an image-plane control grid.
    src = pixels[border(mask)]
    dst = pixels[border(target)]
    ab = cKDTree(dst).query(src)[1]
    ba = cKDTree(src).query(dst)[1]
    a, b = np.vstack([src, src[ba]]), np.vstack([dst[ab], dst])
    disp = b - a
    length = np.linalg.norm(disp, axis=1)
    disp *= np.minimum(0.46 * sigma / np.maximum(length, 0.01), 1)[:, None]
    splat = np.zeros((H, W, 3), "f")
    np.add.at(
        splat, (a[:, 1].astype(int), a[:, 0].astype(int)), np.c_[disp, np.ones(len(a))]
    )
    smooth = cv2.GaussianBlur(splat, (0, 0), sigma)
    return smooth[:, :, :2] / (smooth[:, :, 2:] + 0.013 / sigma)


def sample(f, uv):
    return cv2.remap(
        f,
        (uv.astype("f") - 0.5).reshape(-1, 1, 2)
        if len(uv) < 32000
        else np.pad(uv.astype("f") - 0.5, ((0, -len(uv) % 512), (0, 0))).reshape(
            -1, 512, 2
        ),
        None,
        cv2.INTER_LINEAR,
    ).reshape(-1, 1 if f.ndim == 2 else f.shape[2])[: len(uv)]


def fit(m, cam):
    history = []
    best = 0
    for sigma in (
        [16] * 3 + [10] * 3 + [6] * 3 + [4] * 4 + [3] * 4 + [2.5] * 8 + [2] * 5
    ):
        z = cast(m, cam)
        score = iou(z > 0)
        history.append(round(score, 6))
        print(sigma, round(score, 5), flush=True)
        if score > best:
            best = score
            vertices = m.vertices.copy()
        uv = project(m.vertices, cam)
        f = field(z > 0, sigma)
        delta = (
            invert(uv + sample(f, uv), view(m.vertices, cam)[:, 2], cam) - m.vertices
        )
        if len(history) >= 18 and max(history[-3:]) - history[-4] < 0.0004:
            break
        m.vertices += delta
    m.vertices = vertices
    return history
