from motion import *
from verify import audit
def sidepoint(p,side):
    x,y,z=p
    return [-4-x if side=='left' else x,y,z]
def joints():
    for j in json.load(open('source/joints.json')):
        if not j['name'].endswith(('elbow','knee')):
            yield j
    for side in ('left','right'):
        for name,center,r,d,parts in [('knee',[16,7,107],5.1,8,['thigh','shin']),('elbow',[29.1,8.35,183],4.1,6,['upper_arm','forearm'])]:
            for k,offset in zip(parts,[d,-d]):
                c=sidepoint(center,side);c[2]+=offset
                yield dict(name=side+'_'+name+'_'+k,c=c,r=r,ball=side+'_'+name,socket=side+'_'+k)
def measure(j):
    c=A(j['c']);r=j['r']
    v=tm.creation.icosphere(subdivisions=5).vertices
    pos=np.tile(c,(len(v),1))
    def hit(k,start,dirs):
        loc,i,_=meshes[k].ray.intersects_location(start,dirs,multiple_hits=False)
        dist=np.full(len(start),np.nan)
        dist[i]=np.linalg.norm(loc-c,axis=1)
        return dist
    inside=hit(j['socket'],pos,v)
    outside=hit(j['socket'],pos+(r+.35)*v,v)
    radius=hit(j['ball'],pos+(r+.22)*v,-v)
    mask=(abs(inside-r-.31)<.04)
    seat=mask & (abs(radius-r)<.05)
    gap=inside[seat]-radius[seat]
    thick=np.where(mask,outside-inside,np.nan)
    return dict(seat_rays=int(seat.sum()),gap_mm=np.percentile(gap,[0,50,100]).round(4).tolist(),
                min_radial_wall_mm=round(float(np.nanmin(thick)),4),
                under_1_5=int(np.sum(thick<1.5)),sampled=int(mask.sum()),
                thinnest_direction=v[np.nanargmin(thick)].round(3).tolist())
def overlaps(transforms):
    objects={k:solids[k].transform(A(t)[:3]) for k,t in transforms.items()}
    return {a+' / '+b:round(vol,6) for a,b in combinations(objects,2) if (vol:=(objects[a]^objects[b]).volume())>1.e-6}
def probes(side):
    w=[36.4,4.7,165];el=[29.1,8.35,177];eu=[29.1,8.35,189];sh=[19,11.5,231];hp=[13,6,160]
    ku=[16,7,115];kl=[16,7,99];an=[18,5.4,30]
    routes={'hand':[[40,3.15,160.55],w],'forearm':[w,[33,6.3,171],el],'elbow':[el,eu],
            'upper_arm':[eu,[23.4,11.4,209],[23.45,11.5,223],[22.7,11.5,229],sh,[-2,6,231]],
            'foot':[[18,4,17],an],'shin':[an,[17,4,45],[16,8,77],kl],'knee':[kl,ku],
            'thigh':[ku,[12,5,140],hp,[-2,6.7,170]],
            'chest':[sh,[-2,6,231]],'pelvis':[hp,[-2,6.7,170]]}
    for k,p in routes.items():
        yield side+'_'+k,[sidepoint(pt,side) for pt in p]
def bent_probes(side,leg):
    # Probes follow each rigid branch into the ball, in the link's local frame.
    routes=dict(probes(side))
    a,b,mid=('thigh','shin','knee') if leg else ('upper_arm','forearm','elbow')
    a,b,mid=[side+'_'+k for k in (a,b,mid)]
    top,bottom=map(A,routes[mid])
    if top[2]<bottom[2]:top,bottom=bottom,top
    near=A(routes[a][1]);far=A(routes[b][-2])
    gauges=[bore([top,near],1.51),bore([bottom,far],1.51)]
    return {u:[round((solids[mid]^turn(g,c,sign*u/2*(1 if leg else -1))).volume(),6)
               for g,c,sign in zip(gauges,[top,bottom],[-1,1])] for u in range(0,121,5)}

def check():
    results={}
    results['parts']={k:audit(m) for k,m in meshes.items()}
    results['bearings']={j['name']:measure(j) for j in joints()}
    results['static_intersections_mm3']=overlaps({k:np.eye(4) for k in solids})
    posed=out/'renders/after_pose.json'
    if posed.exists():results['blender_pose_intersections_mm3']=overlaps(json.load(open(posed)))
    results['sweep_mm3']={side+('_knee' if leg else '_elbow')+('_before' if orig else '_after'):sweep(side,leg,orig) for side in ('left','right') for leg in (True,False) for orig in (False,True)}
    paths=dict(list(probes('left'))+list(probes('right')))
    paths['spine']=[[-2,6.7,170],[-2,7,180],[-2,5.5,204],[-2,6,231],[-2,9,250],[-2,9,277]]
    results['paths_mm']=paths
    results['probe_intersections_mm3']={}
    for name,path in paths.items():
        probe=bore(path,1.51)
        results['probe_intersections_mm3'][name]={k:round(v,6) for k,s in solids.items() if (v:=(s^probe).volume())>1.e-6}
    results['bent_probe_mm3']={side+('_knee' if leg else '_elbow'):bent_probes(side,leg) for side in ('left','right') for leg in (True,False)}
    results['wrist_mm3']={}
    for side in ('left','right'):
        w=A(sidepoint([36.4,4.7,165],side))
        gauge=bore([w,sidepoint([33,6.3,171],side)],1.51)
        results['wrist_mm3'][side]={x:[round((turn(solids[side+'_hand'],w,x)^obj).volume(),6)
            for obj in (solids[side+'_forearm'],gauge)] for x in range(-20,21,5)}
    results['cap_lift_mm3']={str(z):round((solids['head']^solids['headcap'].translate([0,0,z])).volume(),6) for z in np.arange(0,3.5,.25)}
    (out/'joints.json').write_text(json.dumps(list(joints()),indent=2))
    (out/'verification.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    meshes={p.stem:tm.load_mesh(p) for p in out.glob('*.stl')}
    solids={k:solid(m) for k,m in meshes.items()}
    assert all(s.volume()>0 for s in solids.values())
    check()
