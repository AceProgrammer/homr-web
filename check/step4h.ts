// Checks the horizontal path (pieces of one staff), with each staff of a page cut in two: npx tsx check/step4h.ts <dump dir>
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { readNpy } from './npy';
import { useCv } from '../src/image';
import { Staff } from '../src/model';
import { detectSingleStaffs } from '../src/singleStaffs';
import { joinPiecesWithModel } from '../src/staffRelations';

const dir = process.argv[2];
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/hx.json`, 'utf8'));
const p = loadPredictions(dir);
const pieces = detectSingleStaffs(p).staffs.flatMap((s) => { const n = s.grid.length; return [new Staff(s.grid.slice(0, n >> 1)), new Staff(s.grid.slice((n >> 1) + 6))]; });
const j = await joinPiecesWithModel(await loadModel(modelFiles.pieces), p, pieces);
console.log('pairs', JSON.stringify(j.pairs) === JSON.stringify(ref.pairs) ? 'same' : 'differ');
let maxP = 0;
j.prob.forEach((r, k) => r.forEach((v, c) => { maxP = Math.max(maxP, Math.abs(v - ref.prob[k][c])); }));
console.log('prob, largest difference', maxP);
const joined = j.staffs.map((s) => [s.minX, s.maxX, s.grid.length]);
console.log('joined', JSON.stringify(joined) === JSON.stringify(ref.joined) ? 'same' : `differ ${JSON.stringify(joined)} ${JSON.stringify(ref.joined)}`);
void readNpy;
