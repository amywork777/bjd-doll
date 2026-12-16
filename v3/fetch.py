"""Fetch the pinned TripoSG weights and validate safetensors against the hub manifest."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

rev = "2c1c516d22d58db486a058d98d31bb6177344e06"
repo = "VAST-AI/TripoSG"
root = Path("scratch/sg/weights")
root.mkdir(exist_ok=True, parents=True)
info = json.loads(
    subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
        ]
    )
)
assert info["sha"] == rev and info["cardData"]["license"] == "mit"


def fetch(item):
    name = item["rfilename"]
    if not name.endswith((".json", ".safetensors")):
        return
    f = root / name
    assert f.resolve().is_relative_to(root.resolve())
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.exists() or f.stat().st_size != item["size"]:
        subprocess.run(
            [
                "curl",
                "--retry",
                "4",
                "-fsSL",
                "-C",
                "-",
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                "-o",
                str(f),
            ],
            check=True,
        )
    assert f.stat().st_size == item["size"], f
    if "lfs" in item:
        with f.open("rb") as h:
            assert hashlib.file_digest(h, "sha256").hexdigest() == item["lfs"]["sha256"]
    print(name, f.stat().st_size, flush=True)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, info["siblings"]))
