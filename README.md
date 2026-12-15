# BJD mesh project

Start with [REPORT.md](REPORT.md). The STLs in out are in assembled coordinates, Z up, millimeters. The front is negative Y. Source files are kept unchanged.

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
