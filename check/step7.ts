// Checks what the transformer reads on each staff against homr's: npx tsx check/step7.ts <dump dir> [-v]
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { detectSingleStaffs } from '../src/singleStaffs';
import { planStaffs, prepareStaffImage } from '../src/staffParsing';
import { StaffRegions } from '../src/staffRegions';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';
import { Staff2Score, parseStaffTromr } from '../src/transformer';
import type { EncodedSymbol } from '../src/vocabulary';

const dir = process.argv[2];
const verbose = process.argv.includes('-v');
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/staff7.json`, 'utf8'));
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const rows = repairSystemsOfPage(await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, staffs));
const plan = planStaffs(rows);
const regions = new StaffRegions(plan.rows);
const model = new Staff2Score(await loadModel(modelFiles.encoder), await loadModel(modelFiles.decoder));
console.log('staffs', plan.jobs.length, ref.staffs.length);
const str = (s: { r: string; p: string; l: string; a: string; s: string; pos: string }) => [s.r, s.p, s.l, s.a, s.s, s.pos].join(' ');
let totalSame = 0, total = 0, ms = 0, coordMax = 0;
for (const [k, job] of plan.jobs.entries()) {
  const prep = prepareStaffImage(job.staff, p.preprocessed, regions);
  const t0 = performance.now();
  const mine: EncodedSymbol[] = await parseStaffTromr(model, prep.image, prep.staff.isGrandstaff);
  const t = performance.now() - t0; ms += t;
  const want = ref.staffs[k].tromr;
  const a = mine.map((s) => s.toString()), b = want.map(str);
  let same = 0, cd = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (a[i] === b[i]) same++;
    else if (verbose) console.log(`  ${i}: ${a[i]}  vs  ${b[i]}`);
    const c = mine[i].coordinates, w = want[i].c;
    if (c && w) cd = Math.max(cd, Math.abs(c[0] - w[0]), Math.abs(c[1] - w[1]));
  }
  totalSame += a.length === b.length ? same : Math.min(same, a.length, b.length); total += Math.max(a.length, b.length);
  coordMax = Math.max(coordMax, cd);
  console.log(`staff ${k}: ${a.length === b.length && same === a.length ? 'same' : `${same} of ${b.length} same, length ${a.length}`} symbols, coordinates max diff ${cd.toFixed(4)} px, ${(t / 1000).toFixed(1)} s (homr ${ref.staffs[k].seconds.toFixed(1)} s)`);
}
console.log(`symbols ${totalSame} of ${total} same, coordinates max diff ${coordMax.toFixed(4)}, transformer ${(ms / 1000).toFixed(1)} s`);
