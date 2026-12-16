"""Check the delivered archive, masks, projections, pin access and finger attachment."""

import json
from hashlib import sha256
from zipfile import ZipFile

import cv2
import numpy as np
import trimesh as tm
from PIL import Image, ImageChops
from scipy.interpolate import PchipInterpolator

from v2.model import rod
from v3.metric import H, W, iou, target
from v4.check import check_gauge, collisions, read, routes
from v4.hands import controls
from v4.landmarks import unproject
from v4.measure import angles, out, pose, profile, ref, render


def features(meshes, parts):
    result = {}
    records = json.loads((out / "hands.json").read_text())
    for side, paths in controls.items():
        key = side + "_hand"
        m = meshes[key]
        assert m.body_count == 1 and m.is_volume
        pin, wrist = dict(routes())[side + "_arm"][:2]
        data = records[side]
        assert np.allclose(data["pin"], pin)
        for kind, anchor, axis in [
            ("hand", pin, np.array(data["pin_axis"])),
            ("foot", dict(routes())[side + "_leg"][0], np.array([1.0, 0.0, 0.0])),
        ]:
            part = side + "_" + kind
            assert not check_gauge(
                {part: parts[part]}, rod(anchor - 11 * axis, anchor + 11 * axis, 0.75)
            ), part
        samples = []
        for path, tip in zip(paths, data["tips"], strict=True):
            nodes = unproject(key, wrist, path)
            assert np.allclose(tip, nodes[-1])
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
            pts = PchipInterpolator(d, nodes)(np.linspace(0, d[-1], 41))
            assert m.contains(pts).all(), key
            r = tm.proximity.closest_point(m, pts)[1]
            assert r[-1] > 0.70 and np.min(r) > 0.5, (key, r.min(), r[-1])
            assert np.linalg.norm(np.diff(pts, axis=0), axis=1).max() < 2 * r.min()
            samples.append(
                {
                    "tip_radius_mm": round(float(r[-1]), 4),
                    "min_core_radius_mm": round(float(r.min()), 4),
                }
            )
        result[key] = samples
    return result


def audit():
    score = json.loads((out / "metrics.json").read_text())
    cad = json.loads((out / "sla.json").read_text())
    fit = json.loads((out / "verification.json").read_text())
    files = sorted(out.glob("*.stl"))
    assert len(files) == 20
    with ZipFile(out / "doll-v4-stls.zip") as z:
        assert len(z.namelist()) == 20 and z.testzip() is None
        for f in files:
            digest = sha256(f.read_bytes()).hexdigest()
            assert z.read(f.name) == f.read_bytes()
            assert digest == fit["parts"][f.stem]["sha256"] == cad[f.stem]["sha256"]
            assert cad[f.stem]["code"] == 0 and cad[f.stem]["summary"].startswith("OK ")
    meshes, parts = read()
    hits = collisions({k: s.transform(pose(k, angles)[:3]) for k, s in parts.items()})
    assert not hits, hits
    report = {"posed_intersections_mm3": hits, "finger_checks": features(meshes, parts)}
    for version in (3, 4):
        name = f"v{version}"
        regions, mask = render(version)
        assert score[name + "_body"] == iou(mask)
        assert np.array_equal(mask, cv2.imread(str(out / (name + "_mask.png")), 0) > 0)
        for k, a in regions.items():
            rec = score["segments"][k][name]
            assert rec["iou"] == round(iou(a, ref[k]), 5)
            width = lambda x: np.diff(profile(x), axis=1).ravel()
            w = width(ref[k])
            assert rec["mae_px"] == round(float(np.abs(w - width(a))[w > 0].mean()), 3)
    alpha = cv2.imread(str(out / "assembled.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
    assert alpha.shape == (H * 3, W * 3)
    rendered = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_AREA) > 127
    report.update(
        render_mask_iou=iou(rendered, mask), render_photo_iou=iou(rendered, target)
    )
    assert report["render_mask_iou"] > 0.99
    for name in ["body", "hands", "feet"]:
        image = Image.open(out.parent / "renders" / f"compare4_{name}.png")
        w = (image.width - 12) // 3
        n = 1 if name == "body" else 2
        h = image.height // n
        for row in range(n):
            a, b, c = [
                image.crop((x, h * row + 62, x + w, h * (row + 1)))
                for x in [0, w + 6, 2 * w + 12]
            ]
            assert ImageChops.difference(Image.blend(a, b, 0.5), c).getbbox() is None
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", report)


if __name__ == "__main__":
    audit()
