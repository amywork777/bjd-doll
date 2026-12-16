"""Independent 3-D digit curves driven by reference landmarks and a depth fan."""

import json

import numpy as np
from scipy.interpolate import PchipInterpolator

from v2 import model as j
from v4.check import routes
from v4.landmarks import unproject
from v4.measure import out

# The apparent overlap of the far fingers comes from foreshortening.
# Control points go from each metacarpal to its rounded fingertip.
controls = {
    "left": [
        [
            (219, 472, 0, 2.18),
            (221, 480, -0.6, 1.76),
            (223, 488, -1.6, 1.32),
            (225, 494, -1.75, 1.07),
            (226, 499, -1.35, 0.86),
        ],
        [
            (212, 477, -1.3, 1.96),
            (206, 487, -3.5, 1.39),
            (198, 499, -4.15, 1.1),
            (192, 509, -4.25, 0.98),
            (188, 514, -3.55, 0.82),
        ],
        [
            (209, 475, 0.65, 1.93),
            (203, 485, 0.5, 1.46),
            (196, 495, 0.2, 1.11),
            (189, 502, -0.1, 0.98),
            (186, 504, 0.1, 0.83),
        ],
        [
            (206, 475, 3.2, 1.77),
            (200, 483, 3.85, 1.32),
            (196, 491, 4.25, 1.06),
            (190, 498, 4.15, 0.93),
            (188, 501, 4.4, 0.82),
        ],
        [
            (205, 475, 5.5, 1.55),
            (199, 482, 7.45, 1.21),
            (192, 487, 8.25, 1.01),
            (187, 491, 8.55, 0.91),
            (184, 493, 8.8, 0.78),
        ],
    ],
    "right": [
        [
            (387, 445, -0.2, 1.94),
            (391, 451, -2.0, 1.52),
            (394, 456, -3.1, 1.2),
            (398, 461, -3.6, 0.89),
        ],
        [
            (391, 448, 1.1, 1.69),
            (399, 454, 0.5, 1.42),
            (406, 461, 0.15, 1.14),
            (411, 466, 0.24, 0.99),
            (413, 469, 0.35, 0.83),
        ],
        [
            (392, 447, 3.9, 1.92),
            (401, 454, 4.3, 1.36),
            (409, 461, 3.85, 1.15),
            (415, 467, 3.65, 0.97),
            (418, 470, 3.4, 0.81),
        ],
        [
            (391, 446, 6.6, 1.78),
            (399, 452, 7.8, 1.35),
            (406, 458, 8.35, 1.06),
            (411, 464, 8.5, 0.95),
            (414, 467, 8.65, 0.79),
        ],
        [
            (390, 445, 8.1, 1.51),
            (401, 452, 11.05, 1.22),
            (410, 452, 12.6, 0.97),
            (417, 454, 13.3, 0.86),
            (423, 455, 13.6, 0.76),
        ],
    ],
}


def hand(side):
    key = side + "_hand"
    pin, pivot, line = dict(routes())[side + "_arm"][:3]

    def xyz(pts):
        return unproject(key, pivot, pts) - pivot

    curves = []
    for points in controls[side]:
        r = np.array(points)[:, 3]
        nodes = np.c_[xyz(points), r]
        curves.append(nodes)
    bounds = np.vstack([*curves, np.zeros(3 + 1)])[:, :3]
    c = j.Clay(bounds.min(0) - 5, bounds.max(0) + 5, 0.125)
    root = pin - pivot
    j.digit(c, [[0, 0, 0, 2.85], [*(0.63 * root), 3.25], [*root, 3.39]], 1)
    for nodes in curves:
        mid = nodes[0, :3]
        j.digit(
            c,
            [
                [*root, 2.72],
                [*mid, nodes[0, 3] + 0.44],
                [*nodes[1, :3], nodes[1, 3] + 0.16],
            ],
            1.55,
        )
    for nodes in curves:
        # Interpolate phalanges, keeping the fingertip thickness independent of pose.
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nodes[:, :3], axis=0), axis=1))]
        f = PchipInterpolator(s, nodes)
        j.digit(c, f(np.linspace(0, s[-1], 10)), 0.18)
    palm = j.clip(c.finish().translate(pivot), pivot - 1.3 * j.Z, -j.Z)
    # Keep cross-pin entry points on the sides of each palm.
    sight = xyz([(210, 465, 1), (210, 465, 0)])
    across = np.cross(sight[0] - sight[1], root)
    across -= root * (across @ root) / (root @ root)
    direction = across / np.linalg.norm(across)
    solid = j.extremity(palm, pivot, 2.62, pin, line, direction)
    m = j.mesh(solid)
    print(key, m.is_volume, m.body_count, m.bounds, flush=True)
    assert m.is_volume and m.body_count == 1
    m.export(out / (key + ".stl"))
    return {
        "pin": pin.tolist(),
        "pin_axis": direction.tolist(),
        "tips": [(p[-1, :3] + pivot).tolist() for p in curves],
    }


if __name__ == "__main__":
    (out / "hands.json").write_text(
        json.dumps({s: hand(s) for s in ["left", "right"]}, indent=2) + "\n"
    )
