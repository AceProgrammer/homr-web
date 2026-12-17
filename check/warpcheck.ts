// Checks src/warpAffine.ts against cv2.warpAffine (OpenCV's own kernel, IPP off): npx tsx check/warpcheck.ts <cases.json>
import fs from 'node:fs';
import { warpAffineGray } from '../src/warpAffine';
const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let bad = 0;
for (const c of cases) {
  const h = c.src.length, w = c.src[0].length;
  const o = warpAffineGray(Uint8Array.from(c.src.flat()), w, h, c.M.flat(), c.dw, c.dh, 1);
  const want = c.out.flat();
  if (want.some((v: number, i: number) => v !== o[i])) bad++;
}
console.log(`${cases.length - bad} of ${cases.length} cases same`);
