"""Back-project the centreline controls in photo pixels with depth offsets in mm."""

import numpy as np
import trimesh as tm

from v3.metric import invert, view
from v4.measure import angles, cam, pose


def unproject(key, pivot, points):
    mat = pose(key, angles)
    d = view(tm.transform_points([pivot], mat), cam)[0, 2]
    coords = np.asarray(points)
    return tm.transform_points(
        invert(coords[:, :2], coords[:, 2] + d, cam), np.linalg.inv(mat)
    )


def anchor(key, pivot):
    # The axial bore ends in the palm at the transverse anchor.
    p = [216, 467.5, 1] if key == "left_hand" else [381.4, 442.6, 2.0]
    return unproject(key, pivot, [p])[0]
