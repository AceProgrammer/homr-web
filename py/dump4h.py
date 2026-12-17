# Checks the horizontal path (pieces of one staff) by cutting each staff of a page in two.
import sys, os, json
import numpy as np
from homr.main import detect_single_staffs, ProcessingConfig
from homr import staff_relations as sr
from homr.model import Staff

src, out = sys.argv[1], sys.argv[2]
cfg = ProcessingConfig(False, False, False, False, -1, False, False, False, False)
single = detect_single_staffs(src, cfg)
pieces = []
for s in single.staffs:
    n = len(s.grid)
    pieces += [Staff(s.grid[: n // 2]), Staff(s.grid[n // 2 + 6 :])]
hp = sr.horizontal_pairs(pieces)
unit = float(np.median([s.average_unit_size for s in pieces]))
page, scale = sr.page_channels(single.predictions, unit)
crops, feats = sr.horizontal_inputs(page, scale, pieces, hp)
np.save(os.path.join(out, 'hx_crops.npy'), crops)
prob = sr.get_model(sr.horizontal_model_path).predict(crops, feats)
joined = sr.join_staff_pieces(pieces, hp, prob)
json.dump({'pairs': hp, 'feats': feats.tolist(), 'prob': prob.tolist(), 'joined': [[float(s.min_x), float(s.max_x), len(s.grid)] for s in joined]}, open(os.path.join(out, 'hx.json'), 'w'))
print(hp, prob.round(3).tolist())
