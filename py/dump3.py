# Dumps homr's staffs, notes and bar lines for one page as JSON (detect_single_staffs).
import sys, os, json
from homr.main import detect_single_staffs, ProcessingConfig
from homr import model

src, out = sys.argv[1], sys.argv[2]
cfg = ProcessingConfig(False, False, False, False, -1, False, False, False, False)
single = detect_single_staffs(src, cfg)
def sym(s):
    d = {'type': type(s).__name__, 'center': [float(v) for v in s.center]}
    if isinstance(s, model.Note):
        d['position'] = int(s.position)
        d['box'] = [list(map(float, s.box.box[0])), list(map(float, s.box.box[1])), float(s.box.box[2])]
        d['stem'] = None if s.stem is None else [list(map(float, s.stem.box[0])), list(map(float, s.stem.box[1])), float(s.stem.box[2])]
        d['dir'] = None if s.stem_direction is None else s.stem_direction.name
    return d
staffs = [{
    'min': [float(s.min_x), float(s.min_y)], 'max': [float(s.max_x), float(s.max_y)], 'unit': float(s.average_unit_size),
    'grid': [[float(p.x), [float(y) for y in p.y], float(p.angle)] for p in s.grid],
    'symbols': [sym(x) for x in s.symbols],
} for s in single.staffs]
json.dump({'staffs': staffs, 'notes': len(single.notes)}, open(os.path.join(out, 'staffs.json'), 'w'))
print(len(staffs), 'staffs', len(single.notes), 'notes')
