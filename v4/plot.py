"""Draw widths from the same scanlines used for the reported errors."""

import csv
import json

from PIL import Image, ImageDraw, ImageFont

from v4.measure import out


def draw():
    canvas = Image.new("RGB", (1350, 1688), "#f8f7f4")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, s, size, color="#202d35", anchor="lt"):
        pen.text(
            (x, y), s, font=ImageFont.load_default(size), anchor=anchor, fill=color
        )

    text(59, 37, "Limb width in the reference view", 39)
    text(
        60,
        100,
        "Horizontal span in pixels, from the top to the bottom of each visible segment",
        21,
    )
    colors = {"photo": "#25303d", "v3": "#cf6227", "v4": "#008383"}
    for i, (label, key) in enumerate(zip(["Photo", "v3", "v4"], colors, strict=True)):
        x = 920 + 130 * i
        pen.line((x, 65, x + 36, 65), fill=colors[key], width=5)
        text(x + 47, 55, label, 22)
    records = json.loads((out / "metrics.json").read_text())["segments"]
    with (out / "profiles.csv").open() as file:
        rows = list(csv.DictReader(file))
    for i, segment in enumerate(
        ["upper_arm", "forearm", "hand", "thigh", "shin", "foot"]
    ):
        for col, side in enumerate(["left", "right"]):
            k = side + "_" + segment
            x, y = 90 + col * 655, 160 + i * 250
            info = records[k]
            a, b = info["rows"]
            text(x, y, "Image " + side + "   /   " + segment.replace("_", " "), 23)
            text(
                x + 550,
                y + 2,
                "IoU   {:.3f}  to  {:.3f}".format(info["v3"]["iou"], info["v4"]["iou"]),
                19,
                "#415463",
                "rt",
            )
            points = [r for r in rows if r["segment"] == k and a <= int(r["row"]) <= b]
            for px in [0, 20, 40, 60]:
                yy = y + 190 - px * 2.4
                text(x - 12, yy, str(px), 16, "#53606a", "rm")
                pen.line((x, yy, x + 550, yy), fill="#d3d8d8", width=2)
            for pct in [0, 25, 50, 75, 100]:
                text(x + pct * 5.5, y + 201, str(pct) + "%", 15, "#53606a", "mt")
            for key in ["v3", "photo", "v4"]:
                path = [
                    (
                        x + 550 * (int(r["row"]) - a) / (b - a),
                        y + 190 - 2.4 * int(r[key + "_span"]),
                    )
                    for r in points
                ]
                pen.line(
                    path,
                    fill=colors[key],
                    width=5 if key == "photo" else 3,
                    joint="curve",
                )
    canvas.save("out/renders/compare4_profiles.png")


if __name__ == "__main__":
    draw()
