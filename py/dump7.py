# Dumps homr's preparation of every staff image for the transformer (prepare_staff_image), in parse_staffs order.
import sys, os, json
import numpy as np
from homr.main import detect_single_staffs, ProcessingConfig, group_staffs
from homr.system_repair import repair_systems
from homr.debug import Debug
from homr import staff_parsing as sp
import cv2
# Records what parse_staffs reads per staff (transformer, numbers) and the voices it returns.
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

from homr.transformer.configs import Config
config = Config()
config.use_gpu_inference = False

def sym(s):
    return {'r': s.rhythm, 'p': s.pitch, 'l': s.lift, 'a': s.articulation, 's': s.slur, 'pos': s.position,
            'c': None if s.coordinates is None else [float(v) for v in np.asarray(s.coordinates, dtype=np.float64).reshape(-1)],
            'ic': None if getattr(s, 'image_coordinates', None) is None else [float(v) for v in s.image_coordinates]}

staffs = []
orig_tromr = sp.parse_staff_tromr
def tromr_spy(staff, staff_image, config):
    import time
    t = time.time()
    r = orig_tromr(staff=staff, staff_image=staff_image, config=config)
    staffs.append({'grand': bool(staff.is_grandstaff), 'tromr': [sym(x) for x in r], 'seconds': time.time() - t})
    return r
sp.parse_staff_tromr = tromr_spy
orig_numbers = sp.read_numbers
def numbers_spy(staff_image, result, staff):
    r = orig_numbers(staff_image, result, staff)
    staffs[-1]['numbers_out'] = r
    return r
sp.read_numbers = numbers_spy
import base64
import homr.number_recognition as nr
orig_crop = nr.crop_at
def crop_spy(gray, x, lines):
    c = orig_crop(gray, x, lines)
    staffs[-1].setdefault('crops', []).append({'x': float(x), 'top': float(lines.top), 'unit': float(lines.unit),
        'data': base64.b64encode(np.ascontiguousarray(c, dtype=np.uint8).tobytes()).decode()})
    return c
nr.crop_at = crop_spy
orig_read = nr.NumberReader.read
def read_spy(self, crops):
    r = orig_read(self, crops)
    staffs[-1].setdefault('readings', []).append([{'n': x.numerator, 'd': x.denominator, 'c': x.count,
        'pt': x.probability_time_signature, 'pc': x.probability_count} for x in r])
    return r
nr.NumberReader.read = read_spy
voices = sp.parse_staffs(dbg, systems, image, config)
for st in staffs:
    st['numbers'] = [sym(x) for x in st.pop('numbers_out')]
json.dump({'staffs': staffs, 'voices': [[sym(x) for x in v] for v in voices]}, open(os.path.join(out, 'staff7.json'), 'w'))
print(len(staffs), 'staffs', [len(s['tromr']) for s in staffs], 'seconds', [round(s['seconds'], 1) for s in staffs])
