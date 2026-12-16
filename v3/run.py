import json

import numpy as np

from v3.build import construct
from v3.choose import choose
from v3.metric import load, out, solve
from v3.register import rig
from v3.select import align

if __name__ == "__main__":
    from pathlib import Path

    Path("scratch").mkdir(exist_ok=True)
    for seed in [37, 83, 149]:
        align(seed)
    choose()
    chosen = json.loads((out / "selection.json").read_text())["seed"]
    print("Winner", chosen, flush=True)
    base = load("out/v2")
    _, cam = solve(base, [28, 14, 0, 3700, 2.6, 297, 475])
    # Freeze the chosen viewing pose across the final guarded iterations.
    angles = np.array(json.loads(Path("v3/pose.json").read_text()))
    np.save("scratch/cam.npy", cam)
    np.save("scratch/pose.npy", angles)
    print(cam, angles, flush=True)
    _, _, fields, _ = rig(chosen, cam, angles)
    construct(chosen, cam, angles, fields)
    import trimesh as tm

    from v3.finish import refine

    refine({f.stem: tm.load_mesh(f) for f in sorted(out.glob("*.stl"))}, cam, angles)
    from v3.head import make_head
    from v3.portrait import optimize

    optimize(cam)
    make_head(cam)
