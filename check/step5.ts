// Checks the repair of systems against homr's: npx tsx check/step5.ts <dump dir>
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { MultiStaff } from '../src/model';
import { detectSingleStaffs } from '../src/singleStaffs';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/repair.json`, 'utf8'));
const p = loadPredictions(dir);
const systems = await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, detectSingleStaffs(p).staffs);
const desc = (rows: MultiStaff[]): unknown => rows.map((r) => ({ certain: r.certain, staffs: r.staffs.map((s) => [s.minX, s.minY, s.maxX, s.maxY, s.grid.length, s.symbols.length, s.isGrandstaff]) }));
const flat = systems.flatMap((r) => r.staffs);
const cases: Record<string, MultiStaff[]> = {
  grouped: systems,
  alone: flat.map((s) => new MultiStaff([s], [])),
  one: [new MultiStaff(flat, [])],
  pairs: Array.from({ length: Math.ceil(flat.length / 2) }, (_, i) => new MultiStaff(flat.slice(2 * i, 2 * i + 2), [])),
};
for (const [k, rows] of Object.entries(cases)) {
  const r = ref[k];
  const inSame = JSON.stringify(desc(rows)) === JSON.stringify(r.in);
  let out: string;
  try { out = JSON.stringify(desc(repairSystemsOfPage(rows))); } catch (e) { out = `error ${(e as Error).message}`; }
  const same = r.out ? out === JSON.stringify(r.out) : out.startsWith('error');
  console.log(k.padEnd(8), inSame ? 'input same' : 'INPUT DIFFERS', same ? 'repair same' : `repair differs\n ${out}\n ${JSON.stringify(r.out ?? r.error)}`);
}
