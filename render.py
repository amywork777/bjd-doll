import bpy,sys,math,json
from mathutils import Vector,Matrix
from pathlib import Path
from math import radians
args=sys.argv[sys.argv.index('--')+1:]
root=Path.cwd()
dest=root/'out/renders'
dest.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
s.cycles.samples=16
s.cycles.max_bounces=3
s.cycles.use_denoising=True
s.render.resolution_percentage=100
s.world=bpy.data.worlds.new("Studio")
s.world.use_nodes=True
s.world.node_tree.nodes['Background'].inputs[0].default_value=(.46,.48,.54,1)
s.world.node_tree.nodes['Background'].inputs[1].default_value=.49
s.render.film_transparent=False
s.view_settings.look='AgX - Medium High Contrast'
mat=bpy.data.materials.new('Unglazed clay')
mat.use_nodes=True
mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.56,.315,.204,1)
mat.roughness=.56
cam=bpy.data.objects.new('Lens',bpy.data.cameras.new('Lens'))
s.collection.objects.link(cam)
s.camera=cam
cam.data.type='ORTHO'
cam.data.clip_end=3000
for pos,power,size,color in [((-220,-280,430),2500000,220,(1,.93,.83)),((260,-130,240),910000,280,(.82,.88,1)),((90,200,390),3200000,180,(1,.88,.72))]:
    lamp=bpy.data.lights.new('Softbox','AREA')
    lamp.energy=power*.53;lamp.shape='DISK';lamp.size=size;lamp.color=color
    ob=bpy.data.objects.new('Box',lamp);s.collection.objects.link(ob)
    ob.location=pos;ob.rotation_euler=(Vector((0,0,170))-ob.location).to_track_quat('-Z','Y').to_euler()
def rotate(c,a):
    return Matrix.Translation(c) @ Matrix.Rotation(radians(a),4,'X') @ Matrix.Translation(-Vector(c))
def pose(k,before):
    left=k.startswith('left')
    leg=k.endswith(('knee','shin','foot'))
    x,y,z,d=(16,7,107,8) if leg else (29.1,8.35,183,6)
    if left:x=-4-x
    angle=(48 if left else 120)*(1 if leg else -1)
    if not k.endswith(('knee','shin','foot','elbow','forearm','hand')):return Matrix.Identity(4)
    if before:return rotate((x,y,z),angle)
    r=rotate((x,y,z+d),angle/2)
    if k.endswith(('knee','elbow')):return r
    return r @ rotate((x,y,z-d),angle/2)
def explode(k):
    name=k.split('_',1)[-1] if '_' in k else k
    dz=dict(headcap=100,head=69,chest=30,pelvis=7,thigh=-16,knee=-37,shin=-57,foot=-78,upper_arm=28,elbow=9,forearm=-10,hand=-30)[name]
    dx=(1 if k.startswith('right') else -1)*(44 if name in ('hand','forearm','elbow','upper_arm') else 8) if '_' in k else 0
    return Matrix.Translation((dx,0,dz))
for stage in ['after','before']:
    before=stage=='before'
    models={}
    for p in sorted((root/('source/parts' if before else 'out')).glob('*.stl')):
        bpy.ops.wm.stl_import(filepath=str(p))
        o=bpy.context.object
        o.data.materials.append(mat)
        for poly in o.data.polygons:poly.use_smooth=True
        o.data.set_sharp_from_angle(angle=radians(34))
        models[p.stem]=o
    for view,center,eye,scale,w,h in [
        ('face',(-2,0,276),(.32,-1,.04),56,960,980),
        ('front',(-2,4,150),(0,-1,0),324,720,1500),
        ('side',(-2,4,150),(1,0,0),324,660,1500),
        ('exploded',(-2,4,161),(.24,-1,.09),505,900,1640),
        ('posed',(-2,6,170),(1,-.45,.09),299,1100,1400),
        ('cap',(21,7,273),(.08,-.55,1),98,1240,850),
        ('hand',(42,0,157),(.63,-.28,.95),34,960,880)]:
        if args and view not in args:continue
        if before and view=='cap':continue
        for k,o in models.items():
            o.hide_render=(view=='hand' and k not in ('right_hand','right_forearm','right_elbow'))
            o.matrix_world=pose(k,before) if view=='posed' else explode(k) if view=='exploded' else Matrix.Identity(4)
            if view=='cap':
                o.hide_render=k not in ('head','headcap')
                if k=='headcap':o.matrix_world=Matrix.Translation((46,0,-9)) @ rotate((-2,7,285.17),180)
        if view=='posed':
            bpy.context.view_layer.update()
            (dest/(stage+'_pose.json')).write_text(json.dumps({k:[list(v) for v in o.matrix_world] for k,o in models.items()},indent=2))
        cam.location=Vector(center)+Vector(eye).normalized()*600
        cam.rotation_euler=(-Vector(eye)).to_track_quat('-Z','Y').to_euler()
        cam.data.ortho_scale=scale
        s.render.resolution_x=w;s.render.resolution_y=h
        s.render.filepath=str(dest/(stage+'_'+view+'.png'))
        bpy.ops.render.render(write_still=True)
    for o in models.values():bpy.data.objects.remove(o,do_unlink=True)
