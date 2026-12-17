# Dumps homr's shapes for one page as JSON (after dump1.py).
import sys, os, json
import numpy as np
from homr.main import load_and_preprocess_predictions, predict_symbols
from homr.debug import Debug
from homr.bounding_boxes import BoundingEllipse

src, out = sys.argv[1], sys.argv[2]
pred, dbg, _ = load_and_preprocess_predictions(src, False, False, False)
sym = predict_symbols(dbg, pred)
def box(b):
    return {'box': [list(map(float, b.box[0])), list(map(float, b.box[1])), float(b.box[2])], 'poly': np.asarray(b.polygon).reshape(-1).tolist(), 'n': int(len(b.contours))}
json.dump({k: [box(b) for b in getattr(sym, k)] for k in ['noteheads', 'staff_fragments', 'clefs_keys', 'stems_rest', 'bar_lines']}, open(os.path.join(out, 'symbols.json'), 'w'))
