// Checks the staff images for the transformer against homr's: npx tsx check/step6.ts <dump dir>
import fs from 'node:fs';
import { loadCv, loadModel, modelFiles } from './env';
import { loadPredictions } from './load';
import { readNpy } from './npy';
import { type Image, useCv } from '../src/image';
import { type Staff } from '../src/model';
import { detectSingleStaffs } from '../src/singleStaffs';
import { planStaffs, prepareStaffImage } from '../src/staffParsing';
import { StaffRegions } from '../src/staffRegions';
import { groupStaffsWithModels } from '../src/staffRelations';
import { repairSystemsOfPage } from '../src/systemRepair';

const dir = process.argv[2];
const verbose = process.argv.includes('-v');
useCv(await loadCv());
const ref = JSON.parse(fs.readFileSync(`${dir}/staff6.json`, 'utf8'));
const p = loadPredictions(dir);
const { staffs } = detectSingleStaffs(p);
const rows = repairSystemsOfPage(await groupStaffsWithModels(await loadModel(modelFiles.pieces), await loadModel(modelFiles.relations), p, staffs));
const plan = planStaffs(rows);
const regions = new StaffRegions(plan.rows);
console.log('staffs', plan.jobs.length, ref.length);

const desc = (s: Staff) => ({ grid: s.grid.map((q) => [q.x, q.y, q.angle]), symbols: s.symbols.map((x) => [x.constructor.name, x.center[0], x.center[1]]), grand: s.isGrandstaff });
function cmpImg(name: string, mine: Image, file: string): string {
  if (!fs.existsSync(file)) return `${name} -`;
  const r = readNpy(file);
  if (r.shape[0] !== mine.h || r.shape[1] !== mine.w) return `${name} size ${mine.w}x${mine.h} vs ${r.shape[1]}x${r.shape[0]}`;
  let n = 0, mx = 0;
  const d = r.data as Uint8Array;
  const where: string[] = [];
  for (let i = 0; i < d.length; i++) { const e = Math.abs(d[i] - mine.data[i]); if (e) { n++; mx = Math.max(mx, e); if (where.length < 5) where.push(`(${i % mine.w},${Math.floor(i / mine.w)}: ${mine.data[i]} vs ${d[i]})`); } }
  if (verbose && n) console.log(name, where.join(' '));
  return n ? `${name} ${n} px differ (max ${mx})` : `${name} same`;
}
function maxDiff(a: number[], b: number[]): number { let m = 0; a.forEach((v, i) => { m = Math.max(m, Math.abs(v - b[i])); }); return m; }

let t = 0; if (process.env.TRACE) (globalThis as any).TRACE = process.env.TRACE.split(',').map(Number);
plan.jobs.forEach((job, k) => {
  const r = ref[k];
  const t0 = performance.now();
  const prep = prepareStaffImage(job.staff, p.preprocessed, regions);
  t += performance.now() - t0;
  const out: string[] = [`staff ${k}`];
  out.push(JSON.stringify(desc(job.staff)) === JSON.stringify(r.staff_in) ? 'in same' : 'in DIFFER');
  out.push(JSON.stringify(prep.region) === JSON.stringify(r.region) ? 'region same' : `region ${prep.region} vs ${r.region}`);
  const tf = prep.dewarp.tform;
  if (!r.tform || !tf) out.push(`tform ${!!tf} vs ${!!r.tform}`);
  else {
    out.push(JSON.stringify(tf.src) === JSON.stringify(r.tform.src) && JSON.stringify(tf.dst) === JSON.stringify(r.tform.dst) ? 'points same' : 'points DIFFER');
    out.push(JSON.stringify(tf.simplices) === JSON.stringify(r.tform.simplices) ? `triangles same (${tf.simplices.length})` : `triangles DIFFER ${tf.simplices.length} vs ${r.tform.simplices.length}`);
    let md = 0, nm = 0;
    tf.matrices.forEach((m, i) => { const o = r.tform.mats[i]; if (!m || !o) { if (m || o) nm++; return; } md = Math.max(md, maxDiff(m, o.flat())); });
    out.push(`mats ${md === 0 && !nm ? 'same' : `max diff ${md}, ${nm} null mismatch`}`);
  }
  out.push(cmpImg('crop1', prep.crop1, `${dir}/staff6/s${k}_crop1.npy`));
  if (tf) out.push(cmpImg('dewarped', prep.straight, `${dir}/staff6/s${k}_dewarped.npy`));
  out.push(cmpImg('canvas', prep.image, `${dir}/staff6/s${k}_canvas.npy`));
  const so = desc(prep.staff), ro = r.staff_out;
  if (JSON.stringify(so) === JSON.stringify(ro)) out.push('staff out same');
  else {
    const a = so.grid.flatMap((g) => [g[0] as number, ...(g[1] as number[])]), b = ro.grid.flatMap((g: any) => [g[0], ...g[1]]);
    const sa = so.symbols.flatMap((s) => [s[1] as number, s[2] as number]), sb = ro.symbols.flatMap((s: any) => [s[1], s[2]]);
    out.push(`staff out differ: grid ${a.length === b.length ? maxDiff(a, b) : 'len'} symbols ${sa.length === sb.length ? maxDiff(sa, sb) : 'len'}`);
  }
  let tp = 0, tn = 0;
  for (const [x, y, px, py] of r.to_page) { const [qx, qy] = prep.toPage([x, y]); const d = Math.max(Math.abs(qx - px), Math.abs(qy - py)); if (d) tn++; tp = Math.max(tp, d); }
  out.push(tn ? `to page ${tn}/${r.to_page.length} differ, max ${tp}` : 'to page same');
  console.log(out.join(', '));
});
console.log('prepare', Math.round(t), 'ms');
