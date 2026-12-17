// Checks the first steps against homr's own dumps: npx tsx check/step1.ts <dump dir>
import { readNpy } from './npy';
import { loadCv, loadModel, modelFiles } from './env';
import { autocropWithOffset } from '../src/autocrop';
import { resizeImage } from '../src/resize';
import { applyClahe, segment } from '../src/segnet';
import { loadAndPreprocessPredictions } from '../src/pipeline';
import type { Image } from '../src/image';

const dir = process.argv[2];
const cv = await loadCv();
const asImage = (name: string): Image => { const n = readNpy(`${dir}/${name}.npy`); return { h: n.shape[0], w: n.shape[1], c: n.shape[2] ?? 1, data: n.data as Uint8Array }; };
function cmp(name: string, mine: Image) {
  const ref = asImage(name);
  if (ref.w !== mine.w || ref.h !== mine.h || ref.c !== mine.c) { console.log(name, 'SIZE', [ref.w, ref.h, ref.c], [mine.w, mine.h, mine.c]); return; }
  let diff = 0, maxd = 0;
  for (let i = 0; i < ref.data.length; i++) { const d = Math.abs(ref.data[i] - mine.data[i]); if (d) { diff++; maxd = Math.max(maxd, d); } }
  console.log(name.padEnd(22), diff ? `${diff} of ${ref.data.length} differ (max ${maxd})` : 'same');
}
const input = asImage('input');
const t0 = performance.now();
const ac = autocropWithOffset(cv, input);
cmp('autocrop', ac.image);
const rs = resizeImage(ac.image); cmp('resize', rs);
const cl = applyClahe(cv, rs); cmp('clahe', cl);
console.log('to here', Math.round(performance.now() - t0), 'ms');
const segnet = await loadModel(modelFiles.segnet);
const t1 = performance.now();
const seg = await segment(segnet, cl);
console.log('segnet', Math.round(performance.now() - t1), 'ms');
cmp('seg_staff', seg.staff); cmp('seg_symbols', seg.symbols); cmp('seg_stems_rests', seg.stemsRests); cmp('seg_notehead', seg.notehead); cmp('seg_clefs_keys', seg.clefsKeys);
const { predictions: p } = await loadAndPreprocessPredictions(cv, segnet, input);
cmp('pred_original', p.original); cmp('pred_preprocessed', p.preprocessed); cmp('pred_staff', p.staff); cmp('pred_symbols', p.symbols);
cmp('pred_notehead', p.notehead); cmp('pred_clefs_keys', p.clefsKeys); cmp('pred_stems_rest', p.stemsRest);
