from build import *
from itertools import combinations
def load(k,original=False):
    p=out/(k+'.stl')
    return source(k) if original or not p.exists() else solid(tm.load_mesh(p))
def turn(s,c,x):return s.translate(-c).rotate([x,0,0]).translate(c)
def sweep(side,leg,orig=False):
    prefix=side+'_'
    base,linkname,shaft,end=('thigh','knee','shin','foot') if leg else ('upper_arm','elbow','forearm','hand')
    c=A([16,7,107] if leg else [29.1,8.35,183])
    if side=='left':c[0]=-4-c[0]
    dz=A([0,0,8 if leg else 6])
    prox=load(prefix+base,orig)
    distal=load(prefix+shaft,orig)+load(prefix+end,orig)
    if not orig:middle=load(prefix+linkname)
    result={}
    for angle in range(0,121,5):
        x=angle if leg else -angle
        if orig:pieces=[prox,turn(distal,c,x)]
        else:pieces=[prox,turn(middle,c+dz,x/2),turn(turn(distal,c-dz,x/2),c+dz,x/2)]
        result[angle]=[round((a^b).volume(),5) for a,b in combinations(pieces,2)]
    return result
if __name__=='__main__':
    for leg in (True,False):
        r=sweep('right',leg)
        print(leg,{a:v for a,v in r.items() if max(v)>.00001})
    for a,b in [('right_hand','right_forearm'),('right_upper_arm','chest'),('right_thigh','pelvis'),('right_shin','right_foot')]:
        print(a,b,(load(a)^load(b)).volume())
