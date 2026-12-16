"""Summarize the text-to-cad SLA rule check for each STL separately."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

dest = Path("out/v3")
results = {}
cache = dest / "sla.json"
if "--changed" in sys.argv and cache.exists():
    results = json.loads(cache.read_text())
for f in sorted(dest.glob("*.stl")):
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if results.get(f.stem, {}).get("sha256") == digest:
        continue
    result = subprocess.run(
        ["cad", "stl", "dfm", str(f), "--technology", "sla"],
        text=True,
        capture_output=True,
        check=False,
    )
    lines = (result.stdout + result.stderr).splitlines()
    summary = next(
        (a for a in lines if a.startswith(("OK ", "FAILED ", "NOT CHECKED "))), None
    )
    print(f, result.returncode, (summary or lines[-1])[:125], flush=True)
    results[f.stem] = {
        "code": result.returncode,
        "sha256": digest,
        "summary": summary,
        "findings": [a for a in lines if a.startswith(("warning:", "error:"))],
    }
(dest / "sla.json").write_text(json.dumps(results, indent=2) + "\n")
assert len(results) == 20 and all(
    a["code"] == 0 and a["summary"] for a in results.values()
)
