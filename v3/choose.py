import json

import cv2

from v3.keys import bake
from v3.metric import (
    cast,
    fit,
    out,
    score_mesh,
)
from v3.select import align


def choose():
    candidates = [
        json.loads((out / f"raw_{k}.json").read_text()) for k in [37, 83, 149]
    ]
    assert all(c["model"] == "VAST-AI/TripoSG" for c in candidates)
    # Rank by body overlap plus head overlap and distance to annotated edges.
    winner = max(
        candidates, key=lambda r: r["iou"] + 0.25 * r["face_iou"] - 0.02 * r["mean_px"]
    )
    seed = winner["seed"]
    raw, cam, _ = align(seed)
    m = raw.copy()
    history = fit(m, cam)
    fitted = bake(raw, [("Bidirectional silhouette", m.vertices)])
    print(score_mesh(fitted, cam))
    _z, im = cast(fitted, cam, shade=True)
    cv2.imwrite(str(out / "registered.png"), im)
    fitted.export(out / "registered.ply")
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                camera=cam.tolist(),
                iterations=history,
                **score_mesh(fitted, cam),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    choose()
