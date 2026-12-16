"""Freeze the target before fitting. Run in the inference environment."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

root = Path("scratch/sg")
root.mkdir(parents=True, exist_ok=True)
Path("out/v3").mkdir(parents=True, exist_ok=True)
photo = Image.open("doll_reference.png").convert("RGB")
if not (root / "cut.png").exists():
    from rembg import new_session, remove

    remove(photo, session=new_session("u2net")).save(root / "cut.png")
alpha = np.array(Image.open(root / "cut.png"))[:, :, 3]
r, g, b = np.asarray(photo, dtype=int).transpose(2, 0, 1)
# Restrict to warm resin near U2Net's estimate. Remove grey pole and yellow saddle.
mask = (cv2.dilate(alpha, np.ones((7, 7), np.uint8)) > 72) & (r - b >= 49)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
mask = labels == np.argmax(stats[1:, 4]) + 1
# Fill tiny dark slots within the silhouette. Keep the gaps beside the torso.
holes = binary_fill_holes(mask) & ~mask
n, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype("uint8"))
mask |= stats[labels, 4] < 450
mask[424:456, 293:317] &= (g - b < 51)[424:456, 293:317]
print(mask.sum())
Image.fromarray(mask).save("out/v3/target.png")
photo.putalpha(Image.fromarray(mask.astype("uint8") * 255))
photo.save(root / "input.png")
