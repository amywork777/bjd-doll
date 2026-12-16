import json

import cv2
import numpy as np
import trimesh as tm

from v3.check import collisions, read
from v3.frames import pose as frame
from v3.frames import posed
from v3.metric import cast, features, load, out, photo, score_mesh, target


def audit(cam, angles):
    parts = {p.stem: tm.load_mesh(p) for p in out.glob("*.stl")}
    m = posed(parts, angles)
    score = score_mesh(m, cam)
    print(score, flush=True)
    z, im = cast(m, cam, shade=True)
    mask = z > 0
    report = {
        "camera": cam.tolist(),
        "angles": angles.tolist(),
        "v2": score_mesh(load("out/v2"), cam),
        "v3": score,
        "intersection": int((mask & target).sum()),
        "union": int((mask | target).sum()),
        "landmarks": features,
        "registration_history": np.load("scratch/fields.npz")["hist"].tolist(),
    }
    _, solids = read()
    report["posed_intersections_mm3"] = collisions(
        {k: s.transform(frame(k, angles)[:3]) for k, s in solids.items()}
    )
    assert not report["posed_intersections_mm3"], report["posed_intersections_mm3"]
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    cv2.imwrite(str(out / "projected.png"), mask.astype("uint8") * 255)
    error = photo.copy()
    error[mask & ~target] = (219, 167, 52)
    error[target & ~mask] = (130, 35, 225)
    cv2.imwrite(str(out / "error.png"), error)
    overlay = cv2.addWeighted(photo, 0.5, im, 0.5, 0)
    edges = cv2.Canny(
        cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0.9),
        21,
        45,
        L2gradient=True,
    )
    overlay[edges > 0] = [240, 206, 80]
    for group in features.values():
        for x, y in group:
            overlay[y, x] = [100, 30, 255]
    cv2.imwrite(
        str(out / "face_edges.png"),
        cv2.resize(
            overlay[120:220, 238:355], None, fx=7, fy=7, interpolation=cv2.INTER_NEAREST
        ),
    )


if __name__ == "__main__":
    from pathlib import Path

    pose_file = Path("v3/posed.json")
    audit(
        np.load("scratch/cam.npy"),
        np.array(json.loads(pose_file.read_text()))
        if pose_file.exists()
        else np.load("scratch/pose.npy"),
    )
