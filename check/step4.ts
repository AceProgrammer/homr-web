// Checks the grouping of staffs into systems against homr's: npx tsx check/step4.ts <dump dir>
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { readNpy } from './npy';
import { useCv } from '../src/image';
import * as np from '../src/np';
import { detectSingleStaffs } from '../src/singleStaffs';
import { groupStaffs, joinPiecesWithModel, pageChannels, pageInputs, predictRelations } from '../src/staffRelations';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/systems.json`, 'utf8'));
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const [pieces, relations] = [await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations)];
const t0 = performance.now();
const j = await joinPiecesWithModel(pieces, p, staffs);
console.log('h pairs', JSON.stringify(j.pairs), JSON.stringify(ref.h_pairs));
if (ref.h_prob) console.log(' h prob', JSON.stringify(j.prob), JSON.stringify(ref.h_prob));
const joined = j.staffs.map((s) => [s.minX, s.minY, s.maxX, s.maxY, s.grid.length]);
console.log('joined', JSON.stringify(joined) === JSON.stringify(ref.joined) ? 'same' : `differ ${JSON.stringify(joined)} ${JSON.stringify(ref.joined)}`);

const page = pageChannels(p, np.median(j.staffs.map((s) => s.averageUnitSize)));
const pc = readNpy(`${dir}/page_channels.npy`);
const [H, W, C] = pc.shape;
let maxD = 0, nD = 0;
for (let c = 0; c < C; c++) for (let i = 0; i < H * W; i++) { const d = Math.abs(page.layers[c][i] - (pc.data as Float32Array)[i * C + c]); if (d > 0) nD++; if (d > maxD) maxD = d; }
console.log('page channels', page.h, page.w, H, W, nD ? `${nD} values differ, at most ${maxD}` : 'same');

const { pairs, crops } = await pageInputs(p, j.staffs);
console.log('v pairs', JSON.stringify(pairs) === JSON.stringify(ref.v_pairs) ? 'same' : `differ ${JSON.stringify(pairs)} ${JSON.stringify(ref.v_pairs)}`);
const vc = readNpy(`${dir}/v_crops.npy`).data as Float32Array;
maxD = 0; nD = 0;
crops.forEach((c, k) => c.forEach((v, i) => { const d = Math.abs(v - vc[k * c.length + i]); if (d > 1e-7) nD++; if (d > maxD) maxD = d; }));
console.log('v crops', nD ? `${nD} values differ, at most ${maxD}` : `same (at most ${maxD})`);
const prob = await predictRelations(relations, crops);
let maxP = 0;
prob.forEach((r, k) => r.forEach((v, c) => { maxP = Math.max(maxP, Math.abs(v - ref.v_prob[k][c])); }));
console.log('v prob, largest difference', maxP);
const systems = groupStaffs(j.staffs, pairs, prob);
console.log('grouping', Math.round(performance.now() - t0), 'ms');
const mine = systems.map((m) => ({ certain: m.certain, staffs: m.staffs.map((s) => [s.minX, s.minY, s.maxX, s.maxY, s.grid.length, s.symbols.length, s.isGrandstaff]) }));
console.log('systems', JSON.stringify(mine) === JSON.stringify(ref.systems) ? `same (${mine.map((m) => m.staffs.length)})` : `differ\n${JSON.stringify(mine)}\n${JSON.stringify(ref.systems)}`);
