from pathlib import Path
import json, sys
import numpy as np
import trimesh as tm
from manifold3d import Manifold as M, Mesh, OpType
from scipy.interpolate import PchipInterpolator
from skimage.measure import marching_cubes
A=np.array
out=Path('out')
out.mkdir(exist_ok=True)
test=out/'test-first'
test.mkdir(exist_ok=True)
def solid(m):
    return M(Mesh(np.array(m.vertices,np.float32),np.array(m.faces,np.uint32)))
def source(k):return solid(tm.load_mesh('source/parts/'+k+'.stl'))
def mesh(s):
    m=s.to_mesh()
    return tm.Trimesh(m.vert_properties[:,:3],m.tri_verts)
def ball(p,r,n=64):return M.sphere(r,n).translate(p)
def union(items):return M.batch_boolean(list(items),OpType.Add)
def rod(a,b,r,n=48):
    d=A(b)-a
    mat=tm.geometry.align_vectors([0,0,1],d/np.linalg.norm(d))
    mat[:3,3]=a
    return M.cylinder(np.linalg.norm(d),r,r,n).transform(mat[:3])
def bore(path,r=1.56):
    return union([rod(a,b,r) for a,b in zip(path,path[1:])]+[ball(p,r,32) for p in path])
def clip(m,p,n):
    return m.trim_by_plane(n,float(np.dot(n,p)/np.linalg.norm(n)))
def loft(rows):
    # z, x, y, half-width, half-depth
    rows=A(rows)
    z=np.linspace(rows[0,0],rows[-1,0],int(np.ptp(rows[:,0])*2)+2)
    x,y,w,d=PchipInterpolator(rows[:,0],rows[:,1:])(z).T
    n=64
    a=np.arange(n)*2*np.pi/n
    v=np.stack([x[:,None]+w[:,None]*np.cos(a),y[:,None]+d[:,None]*np.sin(a),z[:,None]+0*a],-1).reshape(-1,3)
    i=np.arange(len(v)-n);j=i//n*n+(i+1)%n
    k=np.arange(1,n-1)
    f=np.vstack([np.c_[i,j,j+n],np.c_[i,j+n,i+n],np.c_[k*0,k+1,k],np.c_[k*0,k,k+1]+len(v)-n])
    return solid(tm.Trimesh(v,f))
def mirror(m):return m.mirror([1,0,0]).translate([-4,0,0])
def save(k,s):
    assert s.volume()>0,(k,s.status())
    parts=s.decompose()
    if len(parts)>1:
        print(k,'shells',[round(p.volume(),4) for p in parts][:10])
        s=max(parts,key=lambda p:p.volume())
    m=mesh(s)
    path=out/(k+'.stl')
    m.export(path)
    m=tm.load_mesh(path)
    print(k,len(m.faces),m.is_volume,m.body_count,m.euler_number,round(m.volume,1),flush=True)
    if k in ('right_hand','right_forearm','right_thigh','right_shin','right_knee'):
        (test/path.name).write_bytes(path.read_bytes())
def hand():
    # Smooth union of tapered phalanges in a palm-aligned local frame.
    grid=np.mgrid[-6:27:.115,-13:13:.115,-6:6:.115].astype('f')
    field=None
    def digit(nodes,w):
        nonlocal field
        for a,b in zip(nodes,nodes[1:]):
            v=A(b[:3])-a[:3]
            u=[g-q for g,q in zip(grid,a)]
            t=np.clip(sum(g*h for g,h in zip(u,v))/(v@v),0,1)
            f=np.sqrt(sum((g-h*t)**2 for g,h in zip(u,v)))-a[3]-(b[3]-a[3])*t
            if field is None:field=f
            else:field=np.minimum(field,f)-np.maximum(w-abs(field-f),0)**2/(4*w)
    digit([(0,0,0,2.86),(5,0,0,3.31),(8,0,0,2.43)],.55)
    digit([(7,-3,0,2.13),(8,0,0,2.25),(7.6,3,0,1.98)],1.0)
    digit([(4,-1,0,2.2),(7,-5,-.7,1.65),(9,-7.7,-1,1.25),(11,-10,-.6,.96)],.65)
    for i,(start,end,L) in enumerate([(-3.6,-6.3,20.2),(-1.2,-1.8,22),(1.2,2.4,21),(3.5,6.5,18.2)]):
        digit([(7,start,0,1.51),(10,start*1.13,.32,1.31),(L*.74,end*.81,.1,1.12),
               (L*.9,end*.94,-.52,1.0),(L,end,-1.22-.2*i,.87)],.39)
    v,f,*_=marching_cubes(field,0,spacing=(.115,)*3)
    v+=grid[:,0,0,0]
    x=A([.72,-.31,-.62]);x/=np.linalg.norm(x)
    z=np.cross(x,[0,1,0]);z/=np.linalg.norm(z)
    y=np.cross(z,x)
    c=A([36.4,4.7,165])
    m=tm.Trimesh(v@A([x,y,z])+c,f)
    m.fix_normals()
    pin=c+[3.6,-1.55,-4.45];y=A([0,1,0])
    h=clip(solid(m)+bore([c,pin],3.18),c-[0,0,.38],[0,0,-1])+ball(c,2.9)
    h=h-bore([c,pin])-rod(pin-9*y,pin+9*y,.77)
    for x in range(-22,23,4):
        h-=bore([c,[33,6.3,171]],1.57).translate(-c).rotate([x,0,0]).translate(c)
    return h
def link(a,b,r,sign):
    # Swept mouths face the flexion side. Each pivot contributes 60 degrees.
    # Full cheeks on the visible side, flattened tendon side for flexion.
    mid=(a+b)*.5
    base=rod(a,b,r)
    base=clip(base,mid+[0,sign*3.27,0],[0,-sign,0])
    pad=M.sphere(1,64).scale([r+.75,r+.5,(a[2]-b[2])*.47]).translate(mid+[0,-sign*.85,0])
    t=base+clip(pad,mid+[0,sign*3.27,0],[0,-sign,0])+ball(a,r)+ball(b,r)
    cutters=[bore([a,b])]
    for c,d in [(a,1),(b,-1)]:
        end=([12,5,140] if d==1 else [16,8,77]) if sign==1 else ([23.4,11.4,209] if d==1 else [33,6.3,171])
        v=end-c
        v=v/np.linalg.norm(v)
        for u in np.deg2rad(np.arange(0,64,4))*sign*d:
            direction=tm.transformations.rotation_matrix(-u,[1,0,0])[:3,:3]@v
            cutters.append(rod(c,c+(r+2)*direction,1.61))
    return t-union(cutters)
def cup(s,c,r,d,sign):
    s=s+ball(c,r+2.13)
    s=clip(s,c+[0,0,d*.12],[0,0,d])
    s=clip(s,c,[0,-sign*(.72 if r<5 else .67),d])
    return s-ball(c,r+.31)
def limbs():
    w=A([36.4,4.7,165])
    a=A([29.1,8.35,189]);b=a-[0,0,12]
    k=A([16,7,115]);l=k-[0,0,16]
    ank=A([18,5.4,30])
    hip=A([13,6,160])
    f=loft([[165,36.4,4.7,5.08,5.08],[168,35.4,5.2,4.9,4.9],[171,33.4,6,4.72,4.65],[175,30,8,5.46,5.42],[178,29,8.35,5.3,5.3]])
    f=cup(f+ball(w,5.08),b,4.1,-1,-1)
    f=clip(f,w+[0,0,.15],[0,0,1])-ball(w,3.21)-bore([w,[33,6.3,171],b])
    for sign in (-1,1):f=clip(f,w,[0,sign*.37,1])
    t=source('right_thigh')+ball(hip,7.5)+bore([k,[12,5,140],hip],2.72)
    t=cup(t,k,5.1,1,1)-bore([k,[12,5,140],hip,[-2,6.7,170]])
    sh=source('right_shin')+ball(ank,6.45)
    sh=clip(sh,ank+[0,0,.15],[0,0,1])-ball(ank,4.51)
    sh=cup(sh,l,5.1,-1,1)-bore([ank,[17,4,45],[16,8,77],l])
    c=A([19,11.5,231])
    arm=loft([[188,29.1,8.35,5.9,5.9],[193,28.1,9,5.55,5.48],[201,25.4,10.7,4.8,4.85],[209,23.4,11.4,4.86,5],[217,22.8,11.6,5.27,5.35],[222,23.4,11.5,5.1,5.6],[227,23,11.5,4.8,5.6],[231,22.2,11.5,5.1,5.9],[235,21,11.5,4.8,4.9],[238,19,11.5,3,2.1],[238.5,19,11.5,1,.5]])
    top=clip(arm,c+[.38,0,0],[1,0,.12])
    arm=clip(arm,[0,0,222.74],[0,0,-1])+top+ball(c,5.5)
    arm=cup(arm,a,4.1,1,-1)-bore([a,[23.4,11.4,209],[23.45,11.5,223],[22.7,11.5,229],c,[10,9.14,231]])
    return dict(hand=hand(),forearm=f,thigh=t,shin=sh,knee=link(k,l,5.1,1),elbow=link(a,b,4.1,-1),upper_arm=arm)
if __name__=='__main__':
    for k,s in limbs().items():
        save('right_'+k,s)
        if 'test' not in sys.argv:save('left_'+k,mirror(s))
