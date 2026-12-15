"""Static checks on final, reimported STL files. Units are mm."""
from pathlib import Path
import numpy as np
import trimesh as tm

def wall(mesh, points, normals):
    # Inward normal chords, only to the first exit. Rim samples can be short.
    ray = mesh.ray
    idx, src, loc = ray.intersects_id(points - normals*.001, -normals,
                                      multiple_hits=False, return_locations=True)
    d = np.full(len(points), np.nan)
    d[src] = np.linalg.norm(loc - points[src],axis=1)
    return d

def audit(mesh, n=30000):
    p, face = tm.sample.sample_surface(mesh,n,seed=42)
    d = wall(mesh,p,mesh.face_normals[face])
    return dict(volume_ok=bool(mesh.is_volume), bodies=int(mesh.body_count),
                volume_mm3=round(float(mesh.volume),2),
                min_chord_mm=round(float(np.nanmin(d)),3),
                min_location=p[np.nanargmin(d)].round(3).tolist(),
                fraction_under_1_5=round(float(np.mean(d<1.5)),5),
                missed=int(np.isnan(d).sum()))

def intersection(a,b):
    if np.any(np.maximum(a.bounds[0],b.bounds[0])>np.minimum(a.bounds[1],b.bounds[1])):
        return 0.
    return float(tm.boolean.intersection([a,b],engine='manifold').volume)

if __name__=='__main__':
    import json
    print(json.dumps({p.stem:audit(tm.load_mesh(p)) for p in sorted(Path('out').glob('*.stl'))},indent=2))
