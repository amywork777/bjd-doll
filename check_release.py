"""Run after validation.py to check the final bundle."""
import json
from pathlib import Path
from PIL import Image
from motion import load
import trimesh as tm

out=Path('out')
report=json.loads((out/'verification.json').read_text())
assert len(report['parts'])==len(list(out.glob('*.stl')))==20
for k,info in report['parts'].items():
    m=tm.load_mesh(out/(k+'.stl'))
    assert m.is_volume and m.body_count==1 and info['volume_ok'] and abs(m.volume-info['volume_mm3'])<.01,k
    assert m.euler_number%2==0 and m.is_watertight,k
    assert load(k).volume()>0,k
tests=list((out/'test-first').glob('*.stl'))
assert len(tests)==5 and all(f.read_bytes()==(out/f.name).read_bytes() for f in tests)
assert len(report['bearings'])==18
for k,b in report['bearings'].items():
    assert b['min_radial_wall_mm']>=1.5 and b['seat_rays']>500 and b['gap_mm'][0]>.2,k
assert not report['static_intersections_mm3'] and not report['blender_pose_intersections_mm3']
assert not any(report['probe_intersections_mm3'].values())
assert max(report['cap_lift_mm3'].values())==0
for test in ('sweep_mm3','bent_probe_mm3','wrist_mm3'):
    for k,values in report[test].items():
        if k.endswith('before'):continue
        assert len(values)==(9 if test=='wrist_mm3' else 25) and max(map(max,values.values()))==0,k
for stage in ['before','after']:
    for view in ['face','front','side','exploded','posed','hand']+(['cap'] if stage=='after' else []):
        with Image.open(out/'renders'/(stage+'_'+view+'.png')) as im:
            im.verify()
print('Passed geometry, motion, gauge, test subset and render checks.')
