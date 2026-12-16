"""Render the actual assembly with the solved camera."""

import json

import bpy
import numpy as np
from mathutils import Matrix
from PIL import Image, ImageDraw, ImageFont

from v3.metric import C, H, W, invert, matrix
from v4.frames import pose
from v4.measure import out


def studio(cam, source, name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 3
    sc.render.resolution_x = W * 3
    sc.render.resolution_y = H * 3
    sc.render.resolution_percentage = 100
    sc.world = bpy.data.worlds.new("paper")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.29,
        0.28,
        0.27,
        1,
    )
    sc.render.film_transparent = True
    mat = bpy.data.materials.new("Terra")
    mat.use_nodes = True
    node = mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (0.36, 0.117, 0.047, 1)
    node.inputs["Roughness"].default_value = 0.62
    node.inputs["Specular IOR Level"].default_value = 0.23
    ob = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    sc.collection.objects.link(ob)
    sc.camera = ob
    ob.data.sensor_fit = "VERTICAL"
    ob.data.sensor_height = 36
    ob.data.lens = 36 * cam[3] / H
    ob.data.clip_end = 6000
    t = np.eye(4)
    t[:3, :3] = matrix(cam).T @ np.diag([1, -1, -1])
    t[:3, 3] = invert(C[None], np.zeros(1), cam)[0]
    ob.matrix_world = Matrix(t.tolist())
    for pos, power, size in [
        ([130, -265, 435], 1130000, 150),
        ([-200, -180, 220], 300000, 245),
        ([35, 230, 310], 360000, 140),
    ]:
        light = bpy.data.lights.new("Diffuse", "AREA")
        light.energy = power
        light.size = size
        item = bpy.data.objects.new("Box", light)
        sc.collection.objects.link(item)
        item.location = pos
        from mathutils import Vector

        item.rotation_euler = (
            (Vector([0, 0, 170]) - item.location).to_track_quat("-Z", "Y").to_euler()
        )
    for path in sorted(source.glob("*.stl")):
        bpy.ops.wm.stl_import(filepath=str(path.absolute()))
        bpy.context.object.matrix_world = Matrix(
            pose(
                path.stem, json.loads((out / "metrics.json").read_text())["angles"]
            ).tolist()
        )
        m = bpy.context.object.data
        m.materials.append(mat)
        m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
        m.set_sharp_from_angle(angle=0.65)
    sc.render.filepath = str((out / name).absolute())
    bpy.ops.render.render(write_still=True)


def row(area, factor, title):
    ref = Image.open("doll_reference.png").convert("RGB").crop(area)
    obj = (
        Image.open(out / "assembled.png")
        .convert("RGBA")
        .crop(tuple(i * 3 for i in area))
    )
    w, h = ref.width * factor, ref.height * factor
    ref = ref.resize((w, h), Image.Resampling.LANCZOS)
    render = Image.new("RGB", obj.size, (183, 182, 180))
    render.paste(obj, mask=obj.getchannel("A"))
    render = render.resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (3 * w + 12, h + 62), "#262628")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(24)
    for i, (label, x) in enumerate(
        zip(
            [title, "v4  /  assembled STLs", "50% overlay"],
            [ref, render, Image.blend(ref, render, 0.5)],
        )
    ):
        canvas.paste(x, (i * (w + 6), 62))
        pen.text((i * (w + 6) + 18, 16), label, font=font, fill="white")
    return canvas


if __name__ == "__main__":
    studio(
        json.loads((out / "metrics.json").read_text())["camera"], out, "assembled.png"
    )
    row((143, 65, 461, 882), 2, "Reference").save("out/renders/compare4_body.png")
    for name, boxes in {
        "hands": [(156, 416, 260, 528), (337, 382, 441, 494)],
        "feet": [(208, 731, 320, 875), (294, 707, 406, 851)],
    }.items():
        a, b = [
            row(box, 5, side + "  /  reference")
            for box, side in zip(boxes, ["Image left", "Image right"])
        ]
        canvas = Image.new("RGB", (a.width, 2 * a.height))
        canvas.paste(a)
        canvas.paste(b, (0, a.height))
        canvas.save("out/renders/compare4_" + name + ".png")
