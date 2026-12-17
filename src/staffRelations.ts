// Port of homr/staff_relations.py: decides with two small models which staffs are pieces of one
// staff, and which staffs form a system or a grand staff.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type Image, getCv, pyRound, toMat } from './image';
import { MultiStaff, Staff, StaffPoint } from './model';
import * as np from './np';
import type { InputPredictions, OnnxModel } from './segnet';

export const SEPARATE = 0, SAME_SYSTEM = 1, GRAND_STAFF = 2;
const certainProbability = 0.9;
const pixelsPerUnit = 4, marginUnits = 10, startUnits = 14;
const staffRows = 16, outerRows = 12, gapRows = 40;
const cropHeight = 2 * (outerRows + staffRows) + gapRows;
const cropWidth = (marginUnits + startUnits) * pixelsPerUnit;
const channels = 5;
const SAME_STAFF = 1;
const endUnits = 16;
const hEndWidth = endUnits * pixelsPerUnit;
const hGapWidth = 64;
const hCropWidth = 2 * hEndWidth + hGapWidth;
const hCropHeight = 2 * outerRows + staffRows;

/** np.interp with constant ends. */
export function interp(x: number, xp: number[], fp: number[]): number {
  const n = xp.length;
  if (x < xp[0]) return fp[0];
  if (x > xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  let j = lo;
  if (x >= xp[n - 1]) j = n - 1;
  if (j === n - 1) return fp[j];
  if (xp[j] === x) return fp[j];
  const slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  const r = slope * (x - xp[j]) + fp[j];
  return Number.isNaN(r) ? slope * (x - xp[j + 1]) + fp[j + 1] : r;
}

/** np.linspace with the end point. */
function linspace(a: number, b: number, n: number): number[] {
  const step = (b - a) / (n - 1);
  const r = np.range(0, n).map((i) => (step === 0 ? (i / (n - 1)) * (b - a) : i * step) + a);
  if (n > 1) r[n - 1] = b;
  return r;
}

function lineAt(staff: Staff, line: number, x: number[]): number[] {
  const xs = staff.grid.map((p) => p.x);
  const ys = staff.grid.map((p) => p.y[line < 0 ? p.y.length + line : line]);
  return x.map((v) => interp(v, xs, ys));
}

/** The page as channels at pixelsPerUnit: inverted image, staff, symbols, stems and rests, clefs and keys. */
export interface PageChannels { w: number; h: number; layers: Float32Array[]; scale: number }

export function pageChannels(p: InputPredictions, unitSize: number): PageChannels {
  const cv = getCv();
  const scale = Math.min(1, pixelsPerUnit / unitSize);
  let gray = p.preprocessed;
  if (gray.c === 3) {
    const src = toMat(cv, gray), dst = new cv.Mat();
    cv.cvtColor(src, dst, cv.COLOR_BGR2GRAY);
    gray = { w: gray.w, h: gray.h, c: 1, data: new Uint8Array(dst.data) };
    src.delete(); dst.delete();
  }
  const inverted = (img: Image): Image => {
    const d = new Uint8Array(img.data.length), s = img.data;
    for (let i = 0; i < d.length; i++) d[i] = 255 - s[i];
    return { ...img, data: d };
  };
  // uint8 * 255 as numpy computes it (wraps around), then clipped: the masks hold 0 and 1
  const mask = (img: Image): Image => {
    const d = new Uint8Array(img.data.length), s = img.data;
    for (let i = 0; i < d.length; i++) d[i] = (s[i] * 255) & 255;
    return { ...img, data: d };
  };
  const layers = [inverted(gray), mask(p.staff), mask(p.symbols), mask(p.stemsRest), mask(p.clefsKeys)];
  const w = Math.max(1, pyRound(gray.w * scale)), h = Math.max(1, pyRound(gray.h * scale));
  const out = layers.map((l) => {
    const src = toMat(cv, l), dst = new cv.Mat();
    cv.resize(src, dst, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
    const f = new Float32Array(w * h);
    for (let i = 0; i < f.length; i++) f[i] = Math.fround(dst.data[i] / 255);
    src.delete(); dst.delete();
    return f;
  });
  return { w, h, layers: out, scale };
}

/** cv2.remap with linear interpolation and a black border, for every channel; result is channels x rows x cols. */
function remap(page: PageChannels, mapX: Float32Array, mapY: Float32Array, rows: number, cols: number): Float32Array {
  const cv = getCv();
  const mx = cv.matFromArray(rows, cols, cv.CV_32F, Array.from(mapX));
  const my = cv.matFromArray(rows, cols, cv.CV_32F, Array.from(mapY));
  const out = new Float32Array(channels * rows * cols);
  page.layers.forEach((layer, c) => {
    const src = new cv.Mat(page.h, page.w, cv.CV_32F);
    src.data32F.set(layer);
    const dst = new cv.Mat();
    cv.remap(src, dst, mx, my, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
    out.set(dst.data32F, c * rows * cols);
    src.delete(); dst.delete();
  });
  mx.delete(); my.delete();
  return out;
}

/** Rows of a crop between anchors (row index -> y), for every column. */
function rowsBetween(anchorRows: number[], anchorYs: number[][], cols: number, height: number): Float64Array {
  const rows = new Float64Array(height * cols);
  for (let i = 0; i < anchorRows.length - 1; i++) {
    const start = anchorRows[i], end = anchorRows[i + 1];
    for (let r = start; r < end; r++) {
      const share = (r - start) / (end - start);
      for (let k = 0; k < cols; k++) rows[r * cols + k] = anchorYs[i][k] + share * (anchorYs[i + 1][k] - anchorYs[i][k]);
    }
  }
  return rows;
}

function cropAt(page: PageChannels, x: number[], rows: Float64Array, height: number): Float32Array {
  const cols = x.length;
  const mapX = new Float32Array(height * cols), mapY = new Float32Array(height * cols);
  for (let r = 0; r < height; r++) for (let k = 0; k < cols; k++) { mapX[r * cols + k] = x[k] * page.scale; mapY[r * cols + k] = rows[r * cols + k] * page.scale; }
  return remap(page, mapX, mapY, height, cols);
}

function pairCrop(page: PageChannels, upper: Staff, lower: Staff): Float32Array {
  const unit = (upper.averageUnitSize + lower.averageUnitSize) / 2;
  const left = Math.min(upper.minX, lower.minX);
  const x = np.range(0, cropWidth).map((i) => left + (i / pixelsPerUnit - marginUnits) * unit);
  const ut = lineAt(upper, 0, x), ub = lineAt(upper, -1, x), lt = lineAt(lower, 0, x), lb = lineAt(lower, -1, x);
  const anchorRows = [0, outerRows, outerRows + staffRows, outerRows + staffRows + gapRows, outerRows + 2 * staffRows + gapRows, cropHeight];
  const anchorYs = [ut.map((v) => v - 3 * unit), ut, ub, lt, lb, lb.map((v) => v + 3 * unit)];
  return cropAt(page, x, rowsBetween(anchorRows, anchorYs, x.length, cropHeight), cropHeight);
}

function overlapsHorizontally(upper: Staff, lower: Staff): boolean {
  const overlap = Math.min(upper.maxX, lower.maxX) - Math.max(upper.minX, lower.minX);
  return overlap > 0.3 * Math.min(upper.maxX - upper.minX, lower.maxX - lower.minX);
}

export function verticalPairs(staffs: Staff[]): [number, number][] {
  const order = np.range(0, staffs.length).sort((a, b) => staffs[a].minY - staffs[b].minY);
  const pairs: [number, number][] = [];
  order.forEach((i, pos) => {
    const below = order.slice(pos + 1).filter((j) => overlapsHorizontally(staffs[i], staffs[j]) && staffs[j].minY > staffs[i].minY);
    if (below.length) pairs.push([i, below.reduce((m, j) => (staffs[j].minY < staffs[m].minY ? j : m))]);
  });
  return pairs;
}

function softmax(logits: Float32Array, n: number, k: number): number[][] {
  const f = Math.fround;
  const result: number[][] = [];
  for (let i = 0; i < n; i++) {
    const row = Array.from(logits.subarray(i * k, (i + 1) * k));
    const max = Math.max(...row);
    const e = row.map((v) => f(Math.exp(f(v - max))));
    let s = 0;
    for (const v of e) s = f(s + v);
    result.push(e.map((v) => f(v / s)));
  }
  return result;
}

async function predict(model: OnnxModel, crops: Float32Array[], dims: number[], feats?: Float32Array[]): Promise<number[][]> {
  if (!crops.length) return [];
  const size = crops[0].length;
  const data = new Float32Array(crops.length * size);
  crops.forEach((c, i) => data.set(c, i * size));
  const inputs: Record<string, { data: Float32Array; dims: number[] }> = { crop: { data, dims: [crops.length, ...dims] } };
  if (feats) {
    const fd = new Float32Array(feats.length * feats[0].length);
    feats.forEach((v, i) => fd.set(v, i * v.length));
    inputs.features = { data: fd, dims: [feats.length, feats[0].length] };
  }
  const out = await model.run(inputs);
  const logits = out.logits;
  return softmax(logits.data as Float32Array, crops.length, logits.dims[1]);
}

export async function pageInputs(p: InputPredictions, staffs: Staff[]): Promise<{ pairs: [number, number][]; crops: Float32Array[] }> {
  const pairs = verticalPairs(staffs);
  if (!pairs.length) return { pairs, crops: [] };
  const unit = np.median(staffs.map((s) => s.averageUnitSize));
  const page = pageChannels(p, unit);
  return { pairs, crops: pairs.map(([i, j]) => pairCrop(page, staffs[i], staffs[j])) };
}

export async function predictRelations(model: OnnxModel, crops: Float32Array[]): Promise<number[][]> {
  return predict(model, crops, [channels, cropHeight, cropWidth]);
}

function selectGrandStaffs(pairs: [number, number][], prob: number[][]): number[] {
  const candidates = prob.map((p, k) => [p, k] as const).filter(([p]) => p[GRAND_STAFF] === Math.max(...p) && p[SEPARATE] < 0.5).map(([, k]) => k);
  const used = new Set<number>();
  const selected: number[] = [];
  for (const k of candidates.slice().sort((a, b) => -prob[a][GRAND_STAFF] - -prob[b][GRAND_STAFF])) {
    if (used.has(pairs[k][0]) || used.has(pairs[k][1])) continue;
    used.add(pairs[k][0]); used.add(pairs[k][1]);
    selected.push(k);
  }
  return selected;
}

function mergeGrandStaff(upper: Staff, lower: Staff): Staff {
  const lx = new Set(lower.grid.map((p) => pyRound(p.x)));
  const common = new Set(upper.grid.map((p) => pyRound(p.x)).filter((x) => lx.has(x)));
  if (common.size >= 2) return upper.merge(lower);
  const points = upper.grid.filter((p) => lower.minX <= p.x && p.x <= lower.maxX);
  if (!points.length) return upper;
  const x = points.map((p) => p.x);
  const lines = np.range(0, lower.grid[0].y.length).map((l) => lineAt(lower, l, x));
  const resampled = new Staff(points.map((p, k) => new StaffPoint(p.x, lines.map((l) => l[k]), p.angle)));
  resampled.symbols = lower.symbols;
  const cut = new Staff(points);
  cut.symbols = upper.symbols;
  return cut.merge(resampled);
}

export function groupStaffs(staffs: Staff[], pairs: [number, number][], prob: number[][]): MultiStaff[] {
  const systemOf = np.range(0, staffs.length);
  const find = (i: number): number => { while (systemOf[i] !== i) i = systemOf[i]; return i; };
  pairs.forEach(([i, j], k) => { if (prob[k][SEPARATE] < 0.5) systemOf[find(j)] = find(i); });
  const grand = new Map<number, number>();
  for (const k of selectGrandStaffs(pairs, prob)) grand.set(pairs[k][0], pairs[k][1]);
  const lower = new Set(grand.values());
  const systems = new Map<number, Staff[]>();
  staffs.forEach((s, i) => {
    if (lower.has(i)) return;
    const staff = grand.has(i) ? mergeGrandStaff(s, staffs[grand.get(i)!]) : s;
    const root = find(i);
    if (!systems.has(root)) systems.set(root, []);
    systems.get(root)!.push(staff);
  });
  const uncertain = new Set<number>();
  pairs.forEach(([i, j], k) => { if (find(i) === find(j) && prob[k][SEPARATE] > 1 - certainProbability) uncertain.add(find(i)); });
  const result = [...systems.entries()].map(([root, system]) => new MultiStaff(system, [], system.length > 1 && !uncertain.has(root)));
  return result.sort((a, b) => a.staffs[0].minY - b.staffs[0].minY);
}

/** np.polyfit(xs, ys, 1) by least squares. */
function polyfit1(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  const mx = np.mean(xs), my = np.mean(ys);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxy / sxx;
  return [slope, my - slope * mx];
}

function centerAt(staff: Staff, x: number): number {
  const xs = staff.grid.map((p) => p.x);
  const ys = staff.grid.map((p) => (p.y[0] + p.y[p.y.length - 1]) / 2);
  const last = xs[xs.length - 1];
  if ((xs[0] <= x && x <= last) || xs.length < 2) return interp(x, xs, ys);
  const reach = 20 * staff.averageUnitSize;
  let idx = np.range(0, xs.length).filter((i) => (x > last ? xs[i] >= last - reach : xs[i] <= xs[0] + reach));
  if (idx.length < 2) idx = x > last ? [xs.length - 2, xs.length - 1] : [0, 1];
  const [slope, intercept] = polyfit1(idx.map((i) => xs[i]), idx.map((i) => ys[i]));
  return slope * x + intercept;
}

function offset(left: Staff, right: Staff): number {
  const middle = (left.maxX + right.minX) / 2;
  return centerAt(right, middle) - centerAt(left, middle);
}

function isSameRow(left: Staff, right: Staff): boolean {
  if (right.minX <= left.minX || right.maxX <= left.maxX) return false;
  const unit = (left.averageUnitSize + right.averageUnitSize) / 2;
  return Math.abs(offset(left, right)) < 4 * unit;
}

export function horizontalPairs(staffs: Staff[]): [number, number][] {
  const pairs: [number, number][] = [];
  staffs.forEach((left, i) => {
    const right = np.range(0, staffs.length).filter((j) => j !== i && isSameRow(left, staffs[j]));
    if (right.length) pairs.push([i, right.reduce((m, j) => (staffs[j].minX < staffs[m].minX ? j : m))]);
  });
  return pairs;
}

function horizontalCrop(page: PageChannels, left: Staff, right: Staff): Float32Array {
  const unit = (left.averageUnitSize + right.averageUnitSize) / 2;
  const share = np.range(0, hEndWidth).map((i) => i / hEndWidth);
  const x = [...share.map((s) => left.maxX + (s - 1) * endUnits * unit), ...linspace(left.maxX, right.minX, hGapWidth), ...share.map((s) => right.minX + s * endUnits * unit)];
  const blend = [...new Array(hEndWidth).fill(0), ...linspace(0, 1, hGapWidth), ...new Array(hEndWidth).fill(1)];
  const l0 = lineAt(left, 0, x), r0 = lineAt(right, 0, x), l1 = lineAt(left, -1, x), r1 = lineAt(right, -1, x);
  const tops = x.map((_, k) => (1 - blend[k]) * l0[k] + blend[k] * r0[k]);
  const bottoms = x.map((_, k) => (1 - blend[k]) * l1[k] + blend[k] * r1[k]);
  const anchorRows = [0, outerRows, outerRows + staffRows, hCropHeight];
  const anchorYs = [tops.map((v) => v - 3 * unit), tops, bottoms, bottoms.map((v) => v + 3 * unit)];
  return cropAt(page, x, rowsBetween(anchorRows, anchorYs, x.length, hCropHeight), hCropHeight);
}

function horizontalPairFeatures(left: Staff, right: Staff): Float32Array {
  const unit = (left.averageUnitSize + right.averageUnitSize) / 2;
  return Float32Array.from([
    offset(left, right) / unit,
    (right.minX - left.maxX) / unit / 10,
    Math.log(left.averageUnitSize / right.averageUnitSize),
    (left.maxX - left.minX) / unit / 100,
    (right.maxX - right.minX) / unit / 100,
  ]);
}

function joinPieces(left: Staff, right: Staff): Staff {
  const joined = new Staff([...left.grid, ...right.grid.filter((p) => p.x > left.maxX)]);
  joined.symbols = [...left.symbols, ...right.symbols];
  return joined;
}

export function joinStaffPieces(staffs: Staff[], pairs: [number, number][], prob: number[][]): Staff[] {
  const rightOf = new Map<number, number>();
  pairs.forEach(([i, j], k) => { if (prob[k][SAME_STAFF] > 0.5) rightOf.set(i, j); });
  const used = new Set<number>();
  const result: Staff[] = [];
  for (const i of np.range(0, staffs.length).sort((a, b) => staffs[a].minX - staffs[b].minX)) {
    if (used.has(i)) continue;
    used.add(i);
    let staff = staffs[i], j = i;
    while (rightOf.has(j) && !used.has(rightOf.get(j)!)) {
      j = rightOf.get(j)!;
      used.add(j);
      staff = joinPieces(staff, staffs[j]);
    }
    result.push(staff);
  }
  return result.sort((a, b) => a.minY - b.minY);
}

/** Joins staffs which the model sees as pieces of one staff. */
export async function joinPiecesWithModel(model: OnnxModel, p: InputPredictions, staffs: Staff[]): Promise<{ staffs: Staff[]; pairs: [number, number][]; prob: number[][] }> {
  const pairs = horizontalPairs(staffs);
  if (!pairs.length) return { staffs, pairs, prob: [] };
  const unit = np.median(staffs.map((s) => s.averageUnitSize));
  const page = pageChannels(p, unit);
  const crops = pairs.map(([i, j]) => horizontalCrop(page, staffs[i], staffs[j]));
  const feats = pairs.map(([i, j]) => horizontalPairFeatures(staffs[i], staffs[j]));
  const prob = await predict(model, crops, [channels, hCropHeight, hCropWidth], feats);
  return { staffs: joinStaffPieces(staffs, pairs, prob), pairs, prob };
}

/** group_staffs of homr/main.py: the staffs of a page grouped into systems. */
export async function groupStaffsWithModels(pieces: OnnxModel, relations: OnnxModel, p: InputPredictions, staffs: Staff[]): Promise<MultiStaff[]> {
  const joined = (await joinPiecesWithModel(pieces, p, staffs)).staffs;
  const { pairs, crops } = await pageInputs(p, joined);
  return groupStaffs(joined, pairs, await predictRelations(relations, crops));
}
