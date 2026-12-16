import sys
from math import radians
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

args = sys.argv[1:]
root = Path.cwd()
dest = root / "out/renders"
dest.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 24
s.cycles.max_bounces = 3
s.cycles.use_denoising = True
s.render.resolution_percentage = 100
s.world = bpy.data.worlds.new("Studio")
s.world.use_nodes = True
s.world.node_tree.nodes["Background"].inputs[0].default_value = (0.82, 0.81, 0.79, 1)
s.world.node_tree.nodes["Background"].inputs[1].default_value = 0.62
s.render.film_transparent = False
s.view_settings.look = "AgX - Medium High Contrast"
mat = bpy.data.materials.new("Unglazed clay")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
    0.42,
    0.149,
    0.066,
    1,
)
mat.roughness = 0.56
cam = bpy.data.objects.new("Lens", bpy.data.cameras.new("Lens"))
s.collection.objects.link(cam)
s.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_end = 3000
for pos, power, size, color in [
    ((90, -300, 410), 2500000, 220, (1, 0.93, 0.83)),
    ((-290, -130, 240), 910000, 280, (0.82, 0.88, 1)),
    ((90, 200, 390), 3200000, 180, (1, 0.88, 0.72)),
]:
    lamp = bpy.data.lights.new("Softbox", "AREA")
    lamp.energy = power * 0.36
    lamp.shape = "DISK"
    lamp.size = size
    lamp.color = color
    ob = bpy.data.objects.new("Box", lamp)
    s.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_euler = (
        (Vector((0, 0, 170)) - ob.location).to_track_quat("-Z", "Y").to_euler()
    )
models = {}
for p in sorted((root / "out/v2").glob("*.stl")):
    bpy.ops.wm.stl_import(filepath=str(p))
    o = bpy.context.object
    o.data.materials.append(mat)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    o.data.set_sharp_from_angle(angle=radians(36))
    models[p.stem] = o


def shot(name, center, yaw, pitch, scale, w, h):
    if args and name not in args:
        return
    eye = (
        Matrix.Rotation(radians(-yaw), 3, "Z")
        @ Matrix.Rotation(radians(-pitch), 3, "X")
        @ Vector((0, -1, 0))
    )
    cam.location = Vector(center) + eye * 650
    cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = scale
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.filepath = str(dest / ("v2_" + name + ".png"))
    bpy.ops.render.render(write_still=True)


shot("face", (0, 0, 276), 31, 12, 58, 640, 768)
shot("mask", (0, 0, 276), 0, 0, 58, 640, 768)
shot("body", (0, 0, 155), 29, 14, 328, 720, 1372)
shot("front", (0, 0, 150), 0, 0, 316, 620, 1422)
shot("back", (0, 0, 150), 168, 2, 316, 620, 1422)
shot("side", (0, 0, 150), -90, 0, 316, 620, 1422)
shot("hand", (42, -1, 150), -8, 7, 34, 700, 800)
shot("hip", (0, 0, 174), 25, 10, 57, 820, 580)
from v2.movement import mechanisms, pose

for chain in mechanisms():
    for k, t in pose(chain, 120).items():
        models[k].matrix_world = Matrix(t.tolist())
shot("flex", (0, 7, 184), -72, 4, 266, 1110, 1300)
for k, o in models.items():
    o.hide_render = k not in ("head", "headcap")
    o.matrix_world = Matrix.Identity(4)
models["headcap"].matrix_world = (
    Matrix.Translation((46, 2, 275))
    @ Matrix.Rotation(radians(180), 4, "X")
    @ Matrix.Translation((0, -1, -284))
)
shot("cap", (23, 0, 276), 0, 64, 98, 1080, 660)
