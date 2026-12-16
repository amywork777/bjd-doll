"""Independent replay of the delivered scores, projection and part identities."""

import hashlib
import json
from zipfile import ZipFile

import cv2
import numpy as np
import trimesh as tm
from PIL import Image, ImageChops

from v3.frames import posed
from v3.metric import H, W, cast, iou, out, score_mesh, target


def audit():
    score = json.loads((out / "metrics.json").read_text())
    cad = json.loads((out / "sla.json").read_text())
    fit = json.loads((out / "verification.json").read_text())
    for seed in [37, 83, 149]:
        path = out / "candidates" / f"{seed}-512.ply"
        record = json.loads((out / f"raw_{seed}.json").read_text())
        assert record["model"] == "VAST-AI/TripoSG"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    portrait = json.loads((out / "portrait.json").read_text())
    assert portrait["model"] == "VAST-AI/TripoSG"
    assert (
        hashlib.sha256((out / "candidates" / "311-256.ply").read_bytes()).hexdigest()
        == portrait["sha256"]
    )
    files = sorted(out.glob("*.stl"))
    assert len(files) == 20
    with ZipFile(out / "doll-v3-stls.zip") as z:
        assert len(z.namelist()) == 20
        for f in files:
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            assert z.read(f.name) == f.read_bytes()
            assert digest == fit["parts"][f.stem]["sha256"] == cad[f.stem]["sha256"]
            assert cad[f.stem]["code"] == 0
    parts = {f.stem: tm.load_mesh(f) for f in files}
    cam = score["camera"]
    mesh = posed(parts, score["angles"])
    assert score_mesh(mesh, cam) == score["v3"]
    mask = cast(mesh, cam) > 0
    assert np.array_equal(mask, cv2.imread(str(out / "projected.png"), 0) > 0)
    alpha = cv2.imread(str(out / "assembled.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
    assert alpha.shape == (H * 3, W * 3)
    rendered = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_AREA) > 127
    assert iou(rendered, mask) > 0.99
    print(
        "Render vs ray mask",
        iou(rendered, mask),
        "Render vs target",
        iou(rendered, target),
    )
    for name in ["face", "body"]:
        image = Image.open(out.parent / "renders" / f"compare3_{name}.png")
        w = (image.width - 12) // 3
        a, b, c = [
            image.crop((x, 62, x + w, image.height)) for x in [0, w + 6, 2 * w + 12]
        ]
        assert ImageChops.difference(Image.blend(a, b, 0.5), c).getbbox() is None
    print("PASS", score["v3"])


if __name__ == "__main__":
    audit()
