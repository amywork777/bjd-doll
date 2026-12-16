"""Rebuild from v3, with clean Blender sessions for geometry and rendering."""

import shutil
import subprocess
import sys
from pathlib import Path


def main():
    folder = Path("out/v4")
    folder.mkdir(exist_ok=True)
    for part in ("head", "headcap", "chest", "pelvis"):
        shutil.copyfile(
            folder.parent / "v3" / (part + ".stl"), folder / (part + ".stl")
        )
    for stage in [
        "shafts",
        "hands",
        "feet",
        "measure",
        "plot",
        "check",
        "sla",
        "preview",
        "package",
        "audit",
    ]:
        subprocess.run([sys.executable, "-m", "v4." + stage], check=True)


if __name__ == "__main__":
    main()
