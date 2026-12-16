import numpy as np
from trimesh.transformations import rotation_matrix

from v2.model import X, Z, elbow, knee, roll


def mechanisms():
    for s, p in [(1, "right_"), (-1, "left_")]:
        for leg in [False, True]:
            mid, d, flex, link, top, low, tip = (
                (knee, 4.4, 1, "knee", "thigh", "shin", "foot")
                if leg
                else (elbow, 3.6, -1, "elbow", "upper_arm", "forearm", "hand")
            )
            center = mid * [s, 1, 1]
            yield (
                p + link,
                p + top,
                p + low,
                p + tip,
                center + d * Z,
                center - d * Z,
                flex,
            )


def pose(joint, angle):
    link, _top, low, tip, a, b, flex = joint
    axis = (
        X if flex == 1 else rotation_matrix(np.radians(roll * np.sign(a[0])), Z)[:3, 0]
    )
    theta = np.radians(angle * flex / 2)
    l = rotation_matrix(theta, axis, a)
    f = l @ rotation_matrix(theta, axis, b)
    return {link: l, low: f, tip: f}
