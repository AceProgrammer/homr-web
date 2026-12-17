// Checks the voices of a page against homr's: npx tsx check/step7v.ts <dump dir> [--own] [-v]
// Without --own it feeds homr's own transformer output, so every later step can be compared exactly.
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { detectSingleStaffs } from '../src/singleStaffs';
import { type StaffTokenReader, parseStaffs } from '../src/staffParsing';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';
import { Staff2Score, parseStaffTromr } from '../src/transformer';
import { EncodedSymbol } from '../src/vocabulary';
import { NumberReader } from '../src/numberRecognition';

const dir = process.argv[2];
const own = process.argv.includes('--own'), verbose = process.argv.includes('-v');
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/staff7.json`, 'utf8'));
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const rows = repairSystemsOfPage(await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, staffs));
type S = { r: string; p: string; l: string; a: string; s: string; pos: string; c: number[] | null; ic: number[] | null };
let k = 0;
let readTokens: StaffTokenReader = async () => (ref.staffs[k++].tromr as S[]).map((s) => new EncodedSymbol(s.r, s.p, s.l, s.a, s.s, s.pos, s.c ? [s.c[0], s.c[1]] : null));
if (own) {
  const model = new Staff2Score(await loadModel(modelFiles.encoder), await loadModel(modelFiles.decoder));
  readTokens = (image, staff) => parseStaffTromr(model, image, staff.isGrandstaff);
}
const t0 = performance.now();
const voices = await parseStaffs(rows, p.preprocessed, readTokens, new NumberReader(await loadModel(modelFiles.numbers)));
const ms = performance.now() - t0;
const str = (s: S) => [s.r, s.p, s.l, s.a, s.s, s.pos].join(' ');
let same = 0, total = 0, icMax = 0;
voices.forEach((v, i) => {
  const want = (ref.voices[i] ?? []) as S[];
  const a = v.map((s) => s.toString()), b = want.map(str);
  let n = 0;
  for (let j = 0; j < Math.min(a.length, b.length); j++) {
    if (a[j] === b[j]) n++; else if (verbose) console.log(`  voice ${i} ${j}: ${a[j]} vs ${b[j]}`);
    const ic = v[j].imageCoordinates, w = want[j].ic;
    if (ic && w) icMax = Math.max(icMax, Math.abs(ic[0] - w[0]), Math.abs(ic[1] - w[1]));
    else if (!!ic !== !!w) console.log(`  voice ${i} ${j}: image coordinates ${ic} vs ${w}`);
  }
  same += n; total += Math.max(a.length, b.length);
  console.log(`voice ${i}: ${n} of ${Math.max(a.length, b.length)} same (lengths ${a.length} / ${b.length})`);
});
if (voices.length !== ref.voices.length) console.log(`voices ${voices.length} vs ${ref.voices.length}`);
console.log(`voices: ${same} of ${total} same, image coordinates max diff ${icMax.toExponential(2)}, ${(ms / 1000).toFixed(1)} s`);
