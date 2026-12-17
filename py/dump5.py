# Dumps homr's repair of systems for one page: as grouped, every staff alone, all staffs in one system.
import sys, os, json
import numpy as np
from homr.main import detect_single_staffs, ProcessingConfig, group_staffs
from homr.system_repair import repair_systems
from homr.debug import Debug
from homr.model import MultiStaff

src, out = sys.argv[1], sys.argv[2]
cfg = ProcessingConfig(False, False, False, False, -1, False, False, False, False)
single = detect_single_staffs(src, cfg)
systems = group_staffs(single.predictions, single.staffs)
dbg = Debug(single.predictions.original, src, False)
def desc(rows):
    return [{'certain': bool(r.certain), 'staffs': [[float(s.min_x), float(s.min_y), float(s.max_x), float(s.max_y), len(s.grid), len(s.symbols), bool(s.is_grandstaff)] for s in r.staffs]} for r in rows]
flat = [s for r in systems for s in r.staffs]
cases = {
    'grouped': systems,
    'alone': [MultiStaff([s], []) for s in flat],
    'one': [MultiStaff(flat, [])],
    'pairs': [MultiStaff(flat[i:i + 2], []) for i in range(0, len(flat), 2)],
}
res = {}
for k, rows in cases.items():
    try:
        res[k] = {'in': desc(rows), 'out': desc(repair_systems(dbg, rows))}
    except Exception as e:
        res[k] = {'in': desc(rows), 'error': type(e).__name__}
json.dump(res, open(os.path.join(out, 'repair.json'), 'w'))
print({k: [len(r['staffs']) for r in v['out']] if 'out' in v else v['error'] for k, v in res.items()})
