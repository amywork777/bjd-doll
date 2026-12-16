# 300 mm ball-jointed doll

## v4 · Limbs, hands and feet

[Download the 20 STLs](out/v4/doll-v4-stls.zip) · [3D preview](out/v4/doll.glb) · [Body](out/renders/compare4_body.png) · [Hands](out/renders/compare4_hands.png) · [Feet](out/renders/compare4_feet.png) · [Measurements and fit report](V4.md)

All 12 visible limb segments improved against the reference. Whole-body silhouette IoU rose from 0.908 to 0.943. The right upper arm and wrist rims remain visibly different. Use the v4 parts together. Physical fit remains untested.

[![Reference, v4 hand render and 50% overlay](out/renders/compare4_hands.png)](out/renders/compare4_hands.png)

## v3 · TripoSG image-to-3D prototype

[Print set](out/v3/doll-v3-stls.zip) · [3D preview](out/v3/doll.glb) · [Body comparison](out/renders/compare3_body.png) · [Measurements and rebuild guide](V3.md)

The assembled prototype scores 0.908 silhouette IoU against the photograph, short of the 0.95 goal. The head crop scores 0.974. Use the 20 v3 STLs together. Physical fit remains untested.

[![Photograph, v3 STL render and 50% overlay](out/renders/compare3_face.png)](out/renders/compare3_face.png)

## v2 · Photo-based resin prototype

[Print files](out/v2/doll-v2-stls.zip) · [3D preview](out/v2/doll.glb) · [Face comparison](out/renders/compare_face.png) · [Fit results and rebuild instructions](V2.md)

[![Photograph and v2 STL assembly](out/renders/compare_body.png)](out/renders/compare_body.png)

Use the 20 parts in `out/v2/` together. The root of `out/` and its `test-first/` folder contain the earlier design.

## v0.1 · First fit revision

A 20-part resin print prototype with double-jointed elbows and knees, separate fingers and a removable headcap. The joints have been checked digitally. Physical fit and string tension still need testing.

[Download the v0.1 STLs](https://github.com/amywork777/bjd-doll/releases/download/v0.1/bjd_v2_stls.zip) · [Read the build report](REPORT.md) · [Start with the knee and wrist](out/test-first/)

<p>
  <img src="out/renders/after_front.png" height="350" alt="Front view">
  <img src="out/renders/after_side.png" height="350" alt="Side view">
  <img src="out/renders/after_exploded.png" height="350" alt="Exploded assembly">
  <img src="out/renders/after_posed.png" height="350" alt="Elbow and knee bend test">
</p>
<p>
  <img src="out/renders/after_face.png" width="28%" alt="Facial sculpt">
  <img src="out/renders/after_hand.png" width="30%" alt="Hand sculpt">
  <img src="out/renders/after_cap.png" width="39%" alt="Open head and removable cap">
</p>

<details>
<summary>Rebuild and verify</summary>

The STLs in out are in assembled coordinates, Z up, millimeters. The front is negative Y. Source files are kept unchanged.

Rebuild from the project root with Python 3.12 and Blender 5.2.2.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python inspect_parts.py
.venv/bin/python build.py
.venv/bin/python body.py
blender -b --factory-startup --python-exit-code 1 -P render.py --
.venv/bin/python validation.py
.venv/bin/python check_release.py
```

Validation reads Blender's saved pose transforms. Run the render before validation if poses change. Motion results list intersection volumes in cubic mm. Each revised sweep compares proximal part to link, proximal to distal assembly, then link to distal assembly. Bearing gap triples are minimum, median and maximum over sampled spherical surfaces. Whole-part surface chords can run arbitrarily short at sharp corners. Use the separate radial bearing results for socket walls.

</details>
