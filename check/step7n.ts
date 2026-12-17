// Checks read_numbers against homr, on homr's own transformer output: npx tsx check/step7n.ts <dump dir>
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { detectSingleStaffs } from '../src/singleStaffs';
import { planStaffs, prepareStaffImage } from '../src/staffParsing';
import { StaffRegions } from '../src/staffRegions';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';
import { EncodedSymbol } from '../src/vocabulary';
import { NumberReader, cropAt, readNumbers, staffLines } from '../src/numberRecognition';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/staff7.json`, 'utf8'));
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const rows = repairSystemsOfPage(await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, staffs));
const plan = planStaffs(rows);
const regions = new StaffRegions(plan.rows);
const reader = new NumberReader(await loadModel(modelFiles.numbers));
type S = { r: string; p: string; l: string; a: string; s: string; pos: string; c: number[] | null };
const str = (s: S) => [s.r, s.p, s.l, s.a, s.s, s.pos].join(' ');
let bad = 0, crops = 0, cropsSame = 0, probMax = 0;
for (const [k, job] of plan.jobs.entries()) {
  const prep = prepareStaffImage(job.staff, p.preprocessed, regions);
  const want = ref.staffs[k];
  for (const c of want.crops ?? []) {
    crops++;
    const mine = cropAt(prep.image, c.x, { top: c.top, unit: c.unit });
    const theirs = Buffer.from(c.data, 'base64');
    let d = 0;
    for (let i = 0; i < mine.length; i++) if (mine[i] !== theirs[i]) d++;
    if (d === 0) cropsSame++; else console.log(`  staff ${k} crop at ${c.x}: ${d} pixels differ`);
  }
  if (want.crops?.length) {
    const l = staffLines(prep.staff, prep.image.h)!;
    if (l.top !== want.crops[0].top || l.unit !== want.crops[0].unit) console.log(`  staff ${k} lines ${l.top} ${l.unit} vs ${want.crops[0].top} ${want.crops[0].unit}`);
  }
  const symbols = (want.tromr as S[]).map((s) => new EncodedSymbol(s.r, s.p, s.l, s.a, s.s, s.pos, s.c ? [s.c[0], s.c[1]] : null));
  // record the readings to compare probabilities
  const readings: any[] = [];
  const orig = reader.read.bind(reader);
  reader.read = async (cs) => { const r = await orig(cs); readings.push(r); return r; };
  const out = await readNumbers(reader, prep.image, symbols, prep.staff);
  reader.read = orig;
  const a = out.map((s) => s.toString()), b = (want.numbers as S[]).map(str);
  const same = a.length === b.length && a.every((v, i) => v === b[i]);
  if (!same) bad++;
  (want.readings ?? []).forEach((group: any[], g: number) => group.forEach((r: any, i: number) => {
    const m = readings[g]?.[i];
    if (!m || m.numerator !== r.n || m.denominator !== r.d || m.count !== r.c) console.log(`  staff ${k} reading ${g}.${i} differs`, m, r);
    else probMax = Math.max(probMax, Math.abs(m.probabilityTimeSignature - r.pt), Math.abs(m.probabilityCount - r.pc));
  }));
  const changed = b.filter((v, i) => v !== str(want.tromr[i] ?? {}) ).length;
  console.log(`staff ${k}: ${same ? 'same' : 'DIFFERENT'} (${b.length} symbols, ${(want.readings ?? []).flat().length} readings)`);
  if (!same) for (let i = 0; i < Math.max(a.length, b.length); i++) if (a[i] !== b[i]) console.log(`    ${i}: ${a[i]} vs ${b[i]}`);
}
console.log(`numbers: ${plan.jobs.length - bad} of ${plan.jobs.length} staffs same, crops ${cropsSame} of ${crops} same, probabilities max diff ${probMax.toExponential(2)}`);
