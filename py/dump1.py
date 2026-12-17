# Dump homr's first steps for one page, so the TypeScript port can be checked step by step.
import sys, os, json
import cv2, numpy as np
from homr import color_adjust
from homr.autocrop import autocrop_with_offset
from homr.resize import resize_image
from homr.segmentation.inference_segnet import extract
from homr.main import load_and_preprocess_predictions
from homr.noise_filtering import filter_predictions
from homr.staff_detection import make_lines_stronger
from homr.debug import Debug

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
def save(name, a): np.save(os.path.join(out, name + '.npy'), np.ascontiguousarray(a))
img = cv2.imread(src)
save('input', img)
crop, tl = autocrop_with_offset(img)
save('autocrop', crop)
r = resize_image(crop)
save('resize', r)
pre = color_adjust.apply_clahe(r)
save('clahe', pre)
res = extract(pre, src, step_size=320, use_cache=False, use_gpu_inference=False)
for k in ['staff', 'symbols', 'stems_rests', 'notehead', 'clefs_keys']:
    save('seg_' + k, getattr(res, k).astype(np.uint8))
pred, dbg, _ = load_and_preprocess_predictions(src, False, False, False)
for k in ['original', 'preprocessed', 'notehead', 'symbols', 'staff', 'clefs_keys', 'stems_rest']:
    save('pred_' + k, getattr(pred, k))
json.dump({'topLeft': [int(tl[0]), int(tl[1])], 'cropShape': list(crop.shape)}, open(os.path.join(out, 'info.json'), 'w'))
