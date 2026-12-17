# Random cv2.warpAffine cases (gray, linear, constant border) to pin down OpenCV's arithmetic.
import json, sys
import numpy as np, cv2
if len(sys.argv) > 2 and sys.argv[2] == "noipp": cv2.ipp.setUseIPP(False)
print("ipp", cv2.ipp.useIPP())
rng = np.random.default_rng(1)
cases = []
for k in range(300):
    h, w = int(rng.integers(5, 60)), int(rng.integers(5, 90))
    src = rng.integers(0, 256, (h, w), dtype=np.uint8)
    a = rng.normal(0, 0.2, 4) + np.array([1, 0, 0, 1])
    M = np.array([[a[0], a[1], rng.normal(0, 5)], [a[2], a[3], rng.normal(0, 5)]], dtype=np.float64)
    dw = int(rng.integers(1, 15)) if k % 2 == 0 else int(rng.integers(16, 90))
    dh = int(rng.integers(1, 60))
    out = cv2.warpAffine(src, M, (dw, dh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
    cases.append({'src': src.tolist(), 'M': M.tolist(), 'dw': dw, 'dh': dh, 'out': out.tolist()})
json.dump(cases, open(sys.argv[1], 'w'))
print(cv2.getBuildInformation().split('CPU/HW features')[1][:600])
