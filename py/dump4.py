# Dumps homr's grouping of staffs into systems for one page (group_staffs).
import sys, os, json
import numpy as np
from homr.main import detect_single_staffs, ProcessingConfig
from homr import staff_relations as sr

src, out = sys.argv[1], sys.argv[2]
cfg = ProcessingConfig(False, False, False, False, -1, False, False, False, False)
single = detect_single_staffs(src, cfg)
pred, staffs = single.predictions, single.staffs
res = {}
hp = sr.horizontal_pairs(staffs)
res['h_pairs'] = hp
if hp:
    unit = float(np.median([s.average_unit_size for s in staffs]))
    page, scale = sr.page_channels(pred, unit)
    np.save(os.path.join(out, 'page_channels.npy'), page)
    crops, feats = sr.horizontal_inputs(page, scale, staffs, hp)
    np.save(os.path.join(out, 'h_crops.npy'), crops)
    np.save(os.path.join(out, 'h_feats.npy'), feats)
    res['h_prob'] = sr.get_model(sr.horizontal_model_path).predict(crops, feats).tolist()
joined = sr.join_pieces_with_model(pred, staffs)
res['joined'] = [[float(s.min_x), float(s.min_y), float(s.max_x), float(s.max_y), len(s.grid)] for s in joined]
pairs, crops = sr.page_inputs(pred, joined)
unit = float(np.median([s.average_unit_size for s in joined]))
page, scale = sr.page_channels(pred, unit)
np.save(os.path.join(out, 'page_channels.npy'), page)
np.save(os.path.join(out, 'v_crops.npy'), crops)
prob = sr.get_model().predict(crops)
res['v_pairs'] = pairs
res['v_prob'] = prob.tolist()
systems = sr.group_staffs(joined, pairs, prob)
res['systems'] = [{'certain': bool(m.certain), 'staffs': [[float(s.min_x), float(s.min_y), float(s.max_x), float(s.max_y), len(s.grid), len(s.symbols), bool(s.is_grandstaff)] for s in m.staffs]} for m in systems]
json.dump(res, open(os.path.join(out, 'systems.json'), 'w'))
print(len(systems), 'systems', [len(m.staffs) for m in systems], 'h pairs', len(hp))
