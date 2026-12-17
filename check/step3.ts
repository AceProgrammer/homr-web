// Checks the staffs, notes and bar lines against homr's: npx tsx check/step3.ts <dump dir>
import fs from 'node:fs';
import { loadCv } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { Note } from '../src/model';
import { detectSingleStaffs } from '../src/singleStaffs';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/staffs.json`, 'utf8'));
const t0 = performance.now();
const r = detectSingleStaffs(loadPredictions(dir));
console.log('single staffs', Math.round(performance.now() - t0), 'ms');
console.log('staffs', r.staffs.length, ref.staffs.length, 'notes', r.notes.length, ref.notes);
let shown = 0;
const show = (...a: unknown[]): void => { if (shown++ < 12) console.log(...a); };
r.staffs.forEach((s, i) => {
  const t = ref.staffs[i];
  if (!t) return;
  const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);
  if (!same([s.minX, s.minY], t.min) || !same([s.maxX, s.maxY], t.max) || s.averageUnitSize !== t.unit) show('staff', i, [s.minX, s.minY, s.maxX, s.maxY, s.averageUnitSize], t.min, t.max, t.unit);
  let gridDiff = 0;
  s.grid.forEach((p, j) => { if (!same([p.x, p.y, p.angle], t.grid[j])) { if (gridDiff++ < 2) show(' grid', i, j, JSON.stringify([p.x, p.y, p.angle]), JSON.stringify(t.grid[j])); } });
  let symDiff = 0;
  s.symbols.forEach((x, j) => {
    const u = t.symbols[j];
    const mine: Record<string, unknown> = { type: x.constructor.name, center: x.center };
    if (x instanceof Note) {
      mine.position = x.position; mine.box = x.box.box; mine.stem = x.stem ? x.stem.box : null;
      mine.dir = x.stemDirection === null ? null : x.stemDirection === 1 ? 'UP' : 'DOWN';
    }
    if (!same(mine, u)) { if (symDiff++ < 2) show(' sym', i, j, JSON.stringify(mine), JSON.stringify(u)); }
  });
  console.log(`staff ${i}: grid ${s.grid.length}/${t.grid.length} ${gridDiff ? gridDiff + ' differ' : 'same'}, symbols ${s.symbols.length}/${t.symbols.length} ${symDiff ? symDiff + ' differ' : 'same'}`);
});
