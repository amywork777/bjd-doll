"""Build arched feet from measured heel, instep, ball and toe controls."""

import numpy as np
import trimesh as tm
from scipy.ndimage import gaussian_filter1d

from v2 import model as j
from v3.keys import bake
from v3.metric import cast, matrix, project
from v3.register import ramp
from v4.check import routes
from v4.landmarks import unproject
from v4.measure import angles, cam, out, pose, profile, ref

# u,v, depth offset, transverse and sagittal radii. The right foot is seen obliquely.
feet = {
    "left": (
        [
            (263, 798, 6.1, 5.7, 6.95),
            (265, 811, 3, 5.32, 6.32),
            (267, 824, 1.5, 5.95, 5.5),
            (268, 837, -0.4, 6.95, 4.64),
            (270, 846, -2.3, 7.53, 4.1),
        ],
        [
            (288, 860, -6.25, 2.08),
            (280, 861, -6.85, 1.84),
            (272, 861, -6.95, 1.7),
            (264, 860, -6.45, 1.62),
            (257.8, 858, -5.85, 1.55),
        ],
    ),
    "right": (
        [
            (344, 772, 5.4, 5.8, 6.2),
            (348, 784, 1.1, 5.35, 5.72),
            (351, 795, -4, 4.95, 5.1),
            (354, 805, -8, 5.89, 4.92),
            (356, 814, -11, 6.95, 4.35),
        ],
        [
            (356, 830, -19, 2.1),
            (362, 828.5, -16.5, 1.72),
            (366, 825, -14, 1.55),
            (369, 822, -11.7, 1.36),
            (371, 819, -9.6, 1.17),
        ],
    ),
}


def foot(side):
    key = side + "_foot"
    pin, pivot, line = dict(routes())[side + "_leg"][:3]
    shapes, ends = feet[side]
    sections = unproject(key, pivot, shapes) - pivot
    tips = unproject(key, pivot, ends) - pivot
    c = j.Clay([-18, -31, -37], [18, 16, 6], 0.155)
    c.ell([0, 0, -3.5], [4.12, 4.34, 7.22], 1.4)
    j.digit(c, [[0, 0, -3, 4.38], [0, -0.5, -8.9, 4.7], [*sections[2], 4.34]], 1.9)
    for i, (point, row) in enumerate(zip(sections, shapes)):
        w, d = row[-2:]
        c.ell(point, [w, d, [6.18, 6.28, 6.29, 5.41, 4.1][i]], 3.22)
    for i, (tip, row) in enumerate(zip(tips, ends)):
        radius = row[-1]
        start = sections[-1] + (tip - tips.mean(0)) * 0.67
        mid = 0.4 * start + 0.6 * tip
        mid[2] += 0.32
        j.digit(
            c, [[*start, radius + 0.94], [*mid, radius + 0.24], [*tip, radius]], 0.76
        )
    m = j.mesh(c.finish().translate(pivot))
    v = m.vertices.copy()
    z = v[:, 2]
    mat = pose(key, angles)
    # Fit a 1-D cage across the medial/lateral edges. Broad controls preserve the toe webs.
    world = tm.transform_points(v, mat)
    uv = project(world, cam)
    w = ramp((pivot[2] - z - 3.4) / 5)

    u = v.copy()
    if side == "left":
        u[:, 2] -= u[:, 2].min() * ramp((pivot[2] - u[:, 2] - 10) / 10)
    # Avoid stretching individual toes to fill widths between separated tips.
    w *= ramp(((863 if side == "left" else 836) - uv[:, 1]) / 16)
    edge = profile(ref[key])
    direction = matrix(cam)[0] @ mat[:3, :3]
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    for _ in range(5):
        rendered = (
            cast(tm.Trimesh(tm.transform_points(u, mat), m.faces, process=False), cam)
            > 0
        )
        current = profile(rendered)
        left, right = current.T
        mask = (edge[:, 1] > 0) & (right > 0)
        delta = np.clip(edge - current, -4, 4)
        f = gaussian_filter1d(delta * mask[:, None].astype(float), 3.8, axis=0)
        projected = project(tm.transform_points(u, mat), cam)
        row = projected[:, 1]

        def sample(a, row=row):
            return np.interp(row, np.arange(len(a)) + 0.5, a)

        t = np.clip(
            (projected[:, 0] - sample(left)) / np.maximum(sample(right - left), 1), 0, 1
        )
        shift = (1 - t) * sample(f[:, 0]) + t * sample(f[:, 1])
        u += 0.65 * direction * (w * shift / 2.56)[:, None]
    fitted = bake(m, [("Arch, heel and toe envelope", u)])
    result = j.mesh(j.extremity(j.solid(fitted), pivot, 2.9, pin, line))
    print(key, result.bounds, result.is_volume, result.body_count, flush=True)
    assert result.is_volume and result.body_count == 1
    result.export(out / (key + ".stl"))


if __name__ == "__main__":
    for side in ["left", "right"]:
        foot(side)
