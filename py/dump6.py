# Dumps homr's preparation of every staff image for the transformer (prepare_staff_image), in parse_staffs order.
import sys, os, json
import numpy as np
from homr.main import detect_single_staffs, ProcessingConfig, group_staffs
from homr.system_repair import repair_systems
from homr.debug import Debug
from homr import staff_parsing as sp
import cv2
# The reference is OpenCV's own warpAffine kernel. Intel IPP builds of OpenCV differ by 1 on a few pixels,
# and builds without IPP (ARM, the browser) never use it.
_warp = cv2.warpAffine
def _warp_no_ipp(*a, **k):
    old = cv2.ipp.useIPP()
    cv2.ipp.setUseIPP(False)
    try:
        return _warp(*a, **k)
    finally:
        cv2.ipp.setUseIPP(old)
cv2.warpAffine = _warp_no_ipp

src, out = sys.argv[1], sys.argv[2]
cfg = ProcessingConfig(False, False, False, False, -1, False, False, False, False)
single = detect_single_staffs(src, cfg)
systems = group_staffs(single.predictions, single.staffs)
dbg = Debug(single.predictions.original, src, False)
systems = repair_systems(dbg, systems)
image = single.predictions.preprocessed

def desc_staff(s):
    return {'grid': [[float(p.x), [float(v) for v in p.y], float(p.angle)] for p in s.grid],
            'symbols': [[type(x).__name__, float(x.center[0]), float(x.center[1])] for x in s.symbols],
            'grand': bool(s.is_grandstaff)}

records = []
imgs = {}
orig_dewarp = sp.dewarp_staff_image
orig_crop = sp.crop_image_and_return_new_top
cur = {}
def dewarp_spy(img, staff, index, debug):
    d = orig_dewarp(img, staff, index, debug)
    imgs[f's{index}_crop1'] = img.copy()
    cur['staff_for_dewarp'] = desc_staff(staff)
    t = d.tform
    if t is None or t.triangulation is None:
        cur['tform'] = None
    else:
        cur['tform'] = {'src': t.src_points.tolist(), 'dst': t.dst_points.tolist(),
                        'simplices': t.triangulation.simplices.tolist(),
                        'mats': [None if m is None else m.tolist() for m in t.affine_matrices]}
        imgs[f's{index}_dewarped'] = d.dewarp(img)
    return d
sp.dewarp_staff_image = dewarp_spy

def parse_spy(debug, index, staff, image, regions, config, page_to_input_image=None):
    cur.clear()
    rec = {'index': index, 'staff_in': desc_staff(staff)}
    rec['region'] = [int(v) for v in sp._calculate_region(staff, regions)]
    canvas, tstaff, to_page = sp.prepare_staff_image(debug, index, staff, image, regions)
    imgs[f's{index}_canvas'] = canvas
    rec.update(cur)
    rec['staff_out'] = desc_staff(tstaff)
    pts = [(float(x), float(y)) for y in range(0, canvas.shape[0], 32) for x in range(0, canvas.shape[1], 64)]
    for p in tstaff.grid:
        pts.append((p.x, p.y[2]))
    for s in tstaff.symbols:
        pts.append((float(s.center[0]), float(s.center[1])))
    rec['to_page'] = [[p[0], p[1], *[float(v) for v in to_page(p)]] for p in pts]
    records.append(rec)
    return []
sp.parse_staff_image = parse_spy
sp.parse_staffs(dbg, systems, image, None)
os.makedirs(os.path.join(out, 'staff6'), exist_ok=True)
for k, v in imgs.items():
    np.save(os.path.join(out, 'staff6', k + '.npy'), v)
json.dump(records, open(os.path.join(out, 'staff6.json'), 'w'))
print(len(records), 'staffs', ['T' if r.get('tform') else '-' for r in records])
