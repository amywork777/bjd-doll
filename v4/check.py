"""Measure the actual float32 print meshes, in assembly coordinates."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import trimesh as tm

import validation
from v2.check import joint_specs as old_specs
from v2.check import routes as old_routes
from v2.model import (
    ankle,
    arm_port,
    bore,
    fore_line,
    fore_port,
    fork,
    hip,
    junction,
    rod,
    shin_line,
    shin_port,
    shoulder,
    solid,
    swivel,
    thigh_port,
    waist,
    wrist,
)
from v2.movement import mechanisms as original_mechanisms
from v2.movement import pose
from v4.offset import moved
from validation import measure

dest = Path("out/v4")


def joint_specs():
    for name, c, r, m, f in old_specs():
        yield name, moved(m, c), r, m, f


def mechanisms():
    for link, top, low, tip, a, b, flex in original_mechanisms():
        yield link, top, low, tip, moved(link, a), moved(link, b), flex


def read():
    meshes = {p.stem: tm.load_mesh(p) for p in sorted(dest.glob("*.stl"))}
    validation.meshes = meshes
    solids = {k: solid(m) for k, m in meshes.items()}
    for k, m in meshes.items():
        assert m.is_volume and m.body_count == 1 and solids[k].volume() > 0, k
    return meshes, solids


def collisions(parts):
    return {
        a + "/" + b: round(v, 6)
        for a, b in combinations(parts, 2)
        if (v := (parts[a] ^ parts[b]).volume()) > 1.0e-6
    }


def bearings(meshes):
    data = {}
    for name, c, r, m, f in joint_specs():
        if m not in meshes:
            continue
        j = {"name": name, "c": c.tolist(), "r": r, "ball": m, "socket": f}
        result = measure(j)
        print(
            name,
            result["gap_mm"],
            result["min_radial_wall_mm"],
            result["under_1_5"],
            result["thinnest_direction"],
        )
        data[name] = {**j, **result}
    return data


def routes():
    for name, points in old_routes():
        if name == "spine":
            yield name, points
            continue
        p, kind = name.split("_")
        labels = (
            "hand hand forearm elbow elbow elbow elbow upper_arm upper_arm upper_arm chest"
            if kind == "arm"
            else "foot foot shin knee knee knee knee thigh thigh pelvis"
        ).split()
        path = np.stack(
            [moved(p + "_" + k, v) for k, v in zip(labels, points, strict=True)]
        )
        if kind == "arm":
            from v4.landmarks import anchor

            path[0] = anchor(p + "_hand", path[1])
        yield name, path


def check_gauge(parts, probe):
    return {
        k: round(v, 7) for k, s in parts.items() if (v := (s ^ probe).volume()) > 1e-6
    }


def sweep(parts):
    data = {}
    for j in mechanisms():
        link, top, low, _tip, a, b, flex = j
        scale = [np.sign(a[0]), 1, 1]
        near, far = (thigh_port, shin_port) if flex == 1 else (arm_port, fore_port)
        ga = bore([a, moved(link, near * scale)], 1.51)
        gb = bore([b, moved(link, far * scale)], 1.51)
        data[link] = {}
        for angle in range(0, 121, 5):
            transform = pose(j, angle)
            subset = {k: parts[k].transform(t[:3]) for k, t in transform.items()}
            subset[top] = parts[top]
            hits = collisions(subset)
            # Both moving exits, from the pivot to the first guide on each shaft.
            checks = check_gauge(subset, ga + gb.transform(transform[low][:3]))
            if hits or checks:
                print(link, angle, hits, checks)
            data[link][angle] = [hits, checks]
    return data


def extremities(parts):
    data = {}
    for sign, p in [(1, "right_"), (-1, "left_")]:
        for free, seat, c, point in [
            ("hand", "forearm", wrist, fore_line),
            ("foot", "shin", ankle, shin_line),
            ("thigh", "pelvis", hip, fork),
            ("upper_arm", "chest", shoulder, junction),
        ]:
            center = moved(p + free, c * [sign, 1, 1])
            gauge = bore(
                [
                    center,
                    moved(
                        p + seat if seat not in ("chest", "pelvis") else seat,
                        point * [sign, 1, 1],
                    ),
                ],
                1.51,
            )
            data[p + free] = {}
            for angle in (
                range(-20, 21, 5) if free in ("hand", "foot") else range(-40, 16, 5)
            ):
                s = swivel(parts[p + free], center, angle)
                hits = [
                    round((s ^ t).volume(), 6)
                    for t in [
                        parts[seat if seat in ("pelvis", "chest") else p + seat],
                        gauge,
                    ]
                ]
                if max(hits) > 1e-6:
                    print(p + free, angle, hits)
                data[p + free][angle] = hits
    return data


def fullpose(parts, angle):
    posed = parts.copy()
    for j in mechanisms():
        for k, t in pose(j, angle).items():
            posed[k] = parts[k].transform(t[:3])
    return collisions(posed)


def verify():
    meshes, parts = read()
    assert len(meshes) == 20
    height = max(m.bounds[1, 2] for m in meshes.values()) - min(
        m.bounds[0, 2] for m in meshes.values()
    )
    assert abs(height - 300) < 0.01
    # Negative controls prove that neither an interfering pair nor an obstructed route passes.
    assert collisions({"a": parts["pelvis"], "b": parts["pelvis"].translate([1, 0, 0])})
    assert check_gauge(parts, bore([fork, waist], 3.0))
    report = {
        "height_mm": float(height),
        "parts": {
            k: {
                "watertight": m.is_watertight,
                "consistent": m.is_winding_consistent,
                "bodies": m.body_count,
                "volume_mm3": round(m.volume, 3),
                "sha256": hashlib.sha256(
                    (dest / (k + ".stl")).read_bytes()
                ).hexdigest(),
            }
            for k, m in meshes.items()
        },
    }
    report["bearings"] = bearings(meshes)
    assert len(report["bearings"]) == 18
    for name, b in report["bearings"].items():
        low, median, high = b["gap_mm"]
        assert (
            0.24 <= low
            and high <= 0.38
            and abs(median - 0.30) < 0.02
            and b["min_radial_wall_mm"] >= 1.5
            and b["seat_rays"] > 200
        ), name
    report["assembly_mm3"] = {a: fullpose(parts, a) for a in range(0, 121, 5)}
    assert not any(report["assembly_mm3"].values()), report["assembly_mm3"]
    report["gauge_3_02_mm"] = {
        name: {
            "path": path.tolist(),
            "intersections": check_gauge(parts, bore(path, 1.51)),
        }
        for name, path in routes()
    }
    assert not any(g["intersections"] for g in report["gauge_3_02_mm"].values())
    report["spine_4_4_mm"] = check_gauge(parts, bore(dict(routes())["spine"], 2.2))
    assert not report["spine_4_4_mm"]
    report["link_body_and_port_mm3"] = sweep(parts)
    assert not any(
        a or b for d in report["link_body_and_port_mm3"].values() for a, b in d.values()
    )
    report["single_body_and_port_mm3"] = extremities(parts)
    assert not any(
        max(v) > 1e-6
        for d in report["single_body_and_port_mm3"].values()
        for v in d.values()
    )
    report["lift_mm3"] = {
        str(t): round(
            (
                parts["head"] ^ parts["headcap"].translate(t * np.array([0, 1, 0]))
            ).volume(),
            7,
        )
        for t in np.arange(0, 4.25, 0.25)
    }
    assert max(report["lift_mm3"].values()) < 1e-6
    for x in (-11.42, 11.42):
        for start in (2.86, 4.26):
            assert not check_gauge(
                parts,
                rod(
                    np.array([x, 9.2, 281]) + (start - 4) * np.array([0, 1, 0]),
                    np.array([x, 9.2, 281]) + (start - 3) * np.array([0, 1, 0]),
                    1,
                ),
            )
    (dest / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", height, "mm", len(parts), "parts")


if __name__ == "__main__":
    verify()
