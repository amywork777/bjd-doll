"""Apply a stack of solved offsets as actual Blender shape keys, then bake."""

import bpy
import numpy as np
import trimesh as tm


def bake(template, layers):
    data = bpy.data.meshes.new("Registered topology")
    data.from_pydata(template.vertices.tolist(), [], template.faces.tolist())
    ob = bpy.data.objects.new("Registration", data)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    last = template.vertices
    prev = data.shape_keys.key_blocks[0]
    for label, verts in layers:
        key = ob.shape_key_add(name=label, from_mix=False)
        key.relative_key = prev
        key.data.foreach_set("co", np.ascontiguousarray(verts, "f").ravel())
        key.value = 1.0
        prev = key
        last = verts
    bpy.context.view_layer.update()
    evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(last.shape, "f")
    evaluated.data.vertices.foreach_get("co", co.ravel())
    assert np.max(abs(last - co)) < 0.0002
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(data)
    return tm.Trimesh(co, template.faces, process=False)
