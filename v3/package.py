"""Build a printable zip and a separate, metre-scale glTF preview."""

import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import trimesh as tm

from v3.metric import out as dest


def package():
    checks = json.loads((dest / "verification.json").read_text())["parts"]
    files = sorted(dest.glob("*.stl"))
    assert len(files) == len(checks) == 20
    scene = tm.Scene()
    for f in files:
        assert hashlib.sha256(f.read_bytes()).hexdigest() == checks[f.stem]["sha256"]
        m = tm.load_mesh(f)
        m.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        m.apply_scale(0.001)
        m.visual = tm.visual.TextureVisuals(
            material=tm.visual.material.PBRMaterial(
                baseColorFactor=[178, 108, 72, 255],
                roughnessFactor=0.57,
                metallicFactor=0.0,
            )
        )
        scene.add_geometry(m, geom_name=f.stem, node_name=f.stem)
    scene.export(dest / "doll.glb", include_normals=True)
    loaded = tm.load_scene(dest / "doll.glb")
    assert len(loaded.geometry) == 20 and np.isclose(loaded.extents[1], 0.3)
    with ZipFile(dest / "doll-v3-stls.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    with ZipFile(dest / "doll-v3-stls.zip") as z:
        assert z.testzip() is None and all(
            z.read(f.name) == f.read_bytes() for f in files
        )


if __name__ == "__main__":
    package()
