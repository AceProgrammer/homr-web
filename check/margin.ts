// Prints the two best rhythm logits per decoder step of one staff: npx tsx check/margin.ts <dump dir> <staff>
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { useCv } from '../src/image';
import { detectSingleStaffs } from '../src/singleStaffs';
import { planStaffs, prepareStaffImage } from '../src/staffParsing';
import { StaffRegions } from '../src/staffRegions';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';
import { Staff2Score } from '../src/transformer';
import { Vocabulary } from '../src/vocabulary';

const [dir, k] = [process.argv[2], Number(process.argv[3])];
useCv(await loadCv());
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const rows = repairSystemsOfPage(await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, staffs));
const plan = planStaffs(rows);
const prep = prepareStaffImage(plan.jobs[k].staff, p.preprocessed, new StaffRegions(plan.rows));
const dec = await loadModel(modelFiles.decoder);
const names = [...new Vocabulary().rhythm.keys()];
let step = 0;
const spy = { run: async (f: any) => { const o = await dec.run(f); const d = o.out_rhythms.data as Float32Array;
  const idx = [...d.keys()].sort((a, b) => d[b] - d[a]); console.log(step++, names[idx[0]], d[idx[0]].toFixed(3), names[idx[1]], d[idx[1]].toFixed(3), (d[idx[0]] - d[idx[1]]).toFixed(3)); return o; } };
await new Staff2Score(await loadModel(modelFiles.encoder), spy).predict(prep.image);
