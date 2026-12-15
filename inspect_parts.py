from pathlib import Path
import trimesh as tm
for path in sorted(Path('source').rglob('*.[sS][tT][lL]')):
    m=tm.load_mesh(path)
    print(path.stem, len(m.faces),m.is_volume,m.body_count,m.euler_number, m.bounds.round(2).tolist(),round(m.volume,1))
