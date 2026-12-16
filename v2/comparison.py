"""Crop the original photo and the Cycles renders at the same projected scale."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out = Path("out/renders")
ref = Image.open("doll_reference.png").convert("RGB")


def compare(name, area, shot, size):
    front = Image.open(out / f"v2_{shot}.png").convert("RGB")
    w, h = size
    # Cropping only. Preserve aspect ratios.
    canvas = Image.new("RGB", (2 * w + 9, h + 62), "#252423")
    pen = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default(24)
    for i, (pic, label) in enumerate(
        [(ref.crop(area), "Reference"), (front, "v2   /   assembled STL render")]
    ):
        pic = pic.resize(
            (round(pic.width * h / pic.height), h), Image.Resampling.LANCZOS
        )
        x = i * (w + 9)
        a = (pic.width - w) // 2
        canvas.paste(pic.crop((a, 0, a + w, h)), (x, 62))
        pen.text((x + 20, 16), label, fill="#f6f2ed", font=font)
    canvas.save(out / f"compare_{name}.png")


compare("body", (98, 30, 498, 882), "body", (582, 1236))
compare("face", (233, 77, 363, 228), "face", (640, 768))
