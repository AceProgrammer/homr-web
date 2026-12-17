// Checks the shapes against homr's: npx tsx check/step2.ts <dump dir>
import fs from 'node:fs';
import { loadCv } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { predictSymbols } from '../src/symbols';
import type { AngledBoundingBox } from '../src/boxes';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/symbols.json`, 'utf8'));
const t0 = performance.now();
const s = predictSymbols(loadPredictions(dir));
console.log('shapes', Math.round(performance.now() - t0), 'ms');
const keys: [string, keyof typeof s][] = [['noteheads', 'noteheads'], ['staff_fragments', 'staffFragments'], ['clefs_keys', 'clefsKeys'], ['stems_rest', 'stemsRest'], ['bar_lines', 'barLines']];
for (const [rk, mk] of keys) {
  const mine = s[mk] as AngledBoundingBox[], theirs = ref[rk];
  let boxDiff = 0, polyDiff = 0, nDiff = 0;
  for (let i = 0; i < Math.min(mine.length, theirs.length); i++) {
    const a = mine[i], b = theirs[i];
    if (JSON.stringify(a.box) !== JSON.stringify(b.box)) { if (boxDiff < 2) console.log(' box', i, JSON.stringify(a.box), JSON.stringify(b.box)); boxDiff++; }
    if (JSON.stringify(Array.from(a.polygon)) !== JSON.stringify(b.poly)) { if (polyDiff < 2) console.log(' poly', i, Array.from(a.polygon).slice(0, 8), b.poly.slice(0, 8)); polyDiff++; }
    if (a.contours.length / 2 !== b.n) nDiff++;
  }
  console.log(rk.padEnd(16), mine.length, theirs.length, boxDiff || polyDiff || nDiff ? `boxes ${boxDiff} polygons ${polyDiff} contours ${nDiff} differ` : 'same');
}
