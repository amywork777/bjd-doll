"""Visible first-hit masks at original pixel centres. Sides follow image left and right."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh as tm

from v2.model import elbow, knee
from v3.frames import pose as old_pose
from v3.metric import cast, invert, iou, photo, pixels, target
from v4.frames import pose
from v4.offset import moved

out = Path("out/v4")
base = json.loads(Path("out/v3/metrics.json").read_text())
cam = base["camera"]
angles = base["angles"]
# Visible seam boundaries traced on the photo. Use the fixed v3 target for all outer edges.
areas = {
    "left_upper_arm": [
        (214, 253),
        (250, 253),
        (257, 254),
        (264, 259),
        (268, 270),
        (262, 291),
        (254, 325),
        (252, 358),
        (211, 351),
    ],
    "left_forearm": [
        (211, 351),
        (252, 358),
        (251, 379),
        (232, 437),
        (230, 454),
        (194, 451),
    ],
    "left_hand": [(194, 451), (230, 454), (238, 527), (161, 527)],
    "right_upper_arm": [
        (334, 249),
        (382, 247),
        (376, 341),
        (330, 347),
        (330, 311),
        (337, 307),
        (340, 296),
        (336, 278),
    ],
    "right_forearm": [
        (330, 347),
        (376, 341),
        (395, 423),
        (362, 434),
        (350, 398),
        (338, 370),
    ],
    "right_hand": [(362, 434), (395, 423), (441, 421), (441, 490), (362, 490)],
    "left_thigh": [
        (236, 427),
        (250, 405),
        (260, 400),
        (278, 399),
        (294, 405),
        (298, 446),
        (297, 493),
        (295, 610),
        (214, 586),
        (214, 519),
        (236, 477),
    ],
    "right_thigh": [
        (300, 435),
        (312, 416),
        (323, 400),
        (336, 391),
        (345, 397),
        (359, 433),
        (362, 481),
        (383, 577),
        (303, 584),
    ],
    "left_shin": [(214, 586), (295, 610), (295, 780), (218, 780)],
    "right_shin": [(303, 584), (383, 577), (392, 752), (308, 756)],
    "left_foot": [(218, 780), (295, 780), (312, 881), (218, 881)],
    "right_foot": [(308, 756), (392, 752), (407, 852), (326, 852)],
}


def masks():
    result = {}
    for k, poly in areas.items():
        a = cv2.fillPoly(np.zeros(target.shape, np.uint8), [np.array(poly)], 1).astype(
            bool
        )
        result[k] = a & target
    # Ensure each pixel is assigned to a single region at a shared seam.
    used = np.zeros_like(target)
    for a in result.values():
        a[used] = False
        used |= a
    return result


ref = masks()


def render(version):
    transform = old_pose if version == 3 else pose
    parts = {
        p.stem: tm.load_mesh(p) for p in sorted(Path(f"out/v{version}").glob("*.stl"))
    }
    depth = np.full(target.shape, np.inf)
    labels = np.zeros_like(target, dtype=np.uint8)

    def label(k):
        return list(areas).index(k) + 1 if k in areas else 0

    for k, m in parts.items():
        mat = transform(k, angles)
        z = cast(m.apply_transform(mat), cam)
        visible = (z > 0) & (z < depth)
        depth[visible] = z[visible]
        labels[visible] = label(k)
        if k.endswith(("knee", "elbow")):
            side, name = k.split("_")
            v = tm.transform_points(
                invert(pixels[visible], z[visible], cam), np.linalg.inv(mat)
            )
            center = knee if name == "knee" else elbow
            if version == 3:
                from v3.offset import moved as move
            else:
                move = moved
            joint = move(k, center * [-1 if side == "left" else 1, 1, 1])
            near, far = (
                ("thigh", "shin") if name == "knee" else ("upper_arm", "forearm")
            )
            labels[visible] = np.where(
                v[:, 2] > joint[2], label(side + "_" + near), label(side + "_" + far)
            )
    return {k: labels == label(k) for k in areas}, np.isfinite(depth)


def extent(row):
    x = np.flatnonzero(row)
    if not len(x):
        return (0, 0)
    return int(x[0]), int(x[-1] + 1)


def profile(mask):
    return np.array([extent(row) for row in mask])


def compare(versions):
    data = {"camera": cam, "angles": angles, "segments": {}}
    rows = []
    masks_by_version = {"photo": ref}
    for version in versions:
        parts, mask = render(version)
        data[f"v{version}_body"] = iou(mask)
        masks_by_version[f"v{version}"] = parts
        cv2.imwrite(str(out / f"v{version}_mask.png"), mask.astype("uint8") * 255)
    for name, group in masks_by_version.items():
        labels = np.zeros_like(photo)
        for i, (k, a) in enumerate(group.items()):
            labels[a] = [
                (63 + i * 37) % 256,
                (145 + i * 53) % 256,
                (214 + i * 23) % 256,
            ]
        cv2.imwrite(str(out / f"{name}_segments.png"), labels)
    for k, truth in ref.items():
        profiles = {n: profile(m[k]) for n, m in masks_by_version.items()}
        widths = {n: p[:, 1] - p[:, 0] for n, p in profiles.items()}
        region = np.flatnonzero(widths["photo"])
        y0, y1 = int(region.min()), int(region.max())
        record = {"rows": [y0, y1]}
        for n, m in masks_by_version.items():
            w = widths[n]
            record[n] = {
                "iou": round(iou(truth, m[k]), 5),
                "mae_px": round(
                    float(np.mean(np.abs(w[region] - widths["photo"][region]))), 3
                ),
                "max_px": int(w.max()),
                "widths": [
                    int(w[round(y0 + t * (y1 - y0))]) for t in [0.1, 0.3, 0.5, 0.7, 0.9]
                ],
            }
        data["segments"][k] = record
        print(
            k,
            record["rows"],
            *[
                str((n, d["widths"], d["iou"], d["mae_px"]))
                for n, d in record.items()
                if n != "rows"
            ],
        )
        for y in np.flatnonzero(sum(widths.values())):
            rows.append(
                [k, y, *[a for n in profiles for a in (*profiles[n][y], widths[n][y])]]
            )
    print("body", data[f"v{versions[-1]}_body"])
    with (out / "profiles.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["segment", "row"]
            + [n + "_" + t for n in masks_by_version for t in ["start", "stop", "span"]]
        )
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    compare([3] if "--baseline" in sys.argv else [3, 4])
