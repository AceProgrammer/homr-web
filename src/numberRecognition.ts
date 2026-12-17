// Port of homr/number_recognition.py: reads the numbers of time signatures and of multi-measure rests.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { numberOfLinesOnAStaff } from './constants';
import { Fraction } from './fraction';
import { type Image, cvtGray, f32, getCv, pyRound, toMat } from './image';
import { BarLine, type Staff } from './model';
import { median, mean, diff } from './np';
import { pySetOrder } from './pyset';
import type { OnnxModel } from './segnet';
import { EncodedSymbol, nonote } from './vocabulary';
import { warpAffineGray } from './warpAffine';

const CROP_PX = 8, CROP_HALF_WIDTH = 3, CROP_ABOVE = 5, CROP_BELOW = 1;
export const CROP_WIDTH = 2 * CROP_HALF_WIDTH * CROP_PX;
export const CROP_HEIGHT = (CROP_ABOVE + 4 + CROP_BELOW) * CROP_PX;
const DIGIT_CLASSES = 11;
const DENOMINATORS = [0, 1, 2, 4, 8, 16, 32];
const READ_DENOMINATORS = [2, 4, 8, 16];
const minProbability = 0.6;

export interface StaffLines { top: number; unit: number }

/** The five lines of the staff closest to the vertical center of the staff image. */
export function staffLines(staff: Staff, height: number): StaffLines | null {
  const count = numberOfLinesOnAStaff;
  const lengths = staff.grid.map((p) => p.y.length);
  let length = -1, best = -1;
  for (const l of pySetOrder(lengths)) {
    const n = lengths.filter((v) => v === l).length;
    if (n > best) { best = n; length = l; }
  }
  const rows = staff.grid.filter((p) => p.y.length === length).map((p) => p.y);
  const ys = Array.from({ length }, (_, j) => median(rows.map((r) => r[j])));
  let group: number[] | null = null, dist = Infinity;
  for (let i = 0; i < length; i += count) {
    const g = ys.slice(i, i + count);
    const d = Math.abs(mean(g) - height / 2);
    if (d < dist) { dist = d; group = g; }
  }
  if (!group) return null;
  return { top: group[0], unit: median(diff(group)) };
}

/** Ink as 1, background as 0 (Otsu). */
function binarize(gray: Image): Uint8Array {
  const cv = getCv();
  const src = toMat(cv, gray), dst = new cv.Mat();
  try {
    cv.threshold(src, dst, 0, 1, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
    return new Uint8Array(dst.data);
  } finally { src.delete(); dst.delete(); }
}

/** The model input around x, white outside of the image. */
export function cropAt(gray: Image, x: number, lines: StaffLines): Uint8Array {
  const scale = CROP_PX / lines.unit;
  // np.array(..., dtype=np.float32); cv2 takes INTER_AREA as INTER_LINEAR in warpAffine
  const m = [f32(scale), 0, f32(CROP_WIDTH / 2 - x * scale), 0, f32(scale), f32(CROP_ABOVE * CROP_PX - lines.top * scale)];
  return warpAffineGray(gray.data, gray.w, gray.h, m, CROP_WIDTH, CROP_HEIGHT, 255);
}

/** The number of right aligned digit slots and its probability; null if the slots don't form one. */
export function decodeDigits(p: Float32Array, slots: number): [number | null, number] {
  const classes: number[] = [];
  let probability = f32(1);
  for (let s = 0; s < slots; s++) {
    let best = 0;
    for (let k = 1; k < DIGIT_CLASSES; k++) if (p[s * DIGIT_CLASSES + k] > p[s * DIGIT_CLASSES + best]) best = k;
    classes.push(best);
    probability = f32(probability * p[s * DIGIT_CLASSES + best]);
  }
  const digits = classes.filter((c) => c > 0).map((c) => c - 1);
  const firstSet = classes.findIndex((c) => c > 0);
  const leadingEmpty = digits.length ? firstSet : classes.length;
  if (!digits.length || digits.length !== classes.length - leadingEmpty || digits[0] === 0) return [null, probability];
  return [Number(digits.join('')), probability];
}

/** Softmax over rows of n values, in float32 as numpy does on float32 logits. */
function softmax(logits: Float32Array, n: number): Float32Array {
  const out = new Float32Array(logits.length);
  for (let r = 0; r < logits.length; r += n) {
    let max = -Infinity;
    for (let k = 0; k < n; k++) max = Math.max(max, logits[r + k]);
    let s = f32(0);
    for (let k = 0; k < n; k++) { out[r + k] = f32(Math.exp(f32(logits[r + k] - max))); }
    // np.sum over the last axis of float32: pairwise, plain for fewer than 8 values
    s = sumF32(out, r, n);
    for (let k = 0; k < n; k++) out[r + k] = f32(out[r + k] / s);
  }
  return out;
}

function sumF32(a: Float32Array, start: number, n: number): number {
  if (n < 8) { let r = f32(0); for (let i = 0; i < n; i++) r = f32(r + a[start + i]); return r; }
  if (n <= 128) {
    const r = [0, 1, 2, 3, 4, 5, 6, 7].map((j) => a[start + j]);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] = f32(r[j] + a[start + i + j]);
    let res = f32(f32(f32(r[0] + r[1]) + f32(r[2] + r[3])) + f32(f32(r[4] + r[5]) + f32(r[6] + r[7])));
    for (; i < n; i++) res = f32(res + a[start + i]);
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return f32(sumF32(a, start, n2) + sumF32(a, start + n2, n - n2));
}

export interface Reading {
  numerator: number | null;
  denominator: number | null;
  count: number | null;
  probabilityTimeSignature: number;
  probabilityCount: number;
}

export class NumberReader {
  constructor(private readonly model: OnnxModel) {}

  async read(crops: Uint8Array[]): Promise<Reading[]> {
    if (!crops.length) return [];
    const size = CROP_WIDTH * CROP_HEIGHT;
    const batch = new Float32Array(crops.length * size);
    crops.forEach((c, i) => { for (let k = 0; k < size; k++) batch[i * size + k] = f32(c[k] / 255); });
    const out = await this.model.run({ crops: { data: batch, dims: [crops.length, 1, CROP_HEIGHT, CROP_WIDTH] } });
    const nums = out.numerator, dens = out.denominator, counts = out.count;
    const numSlots = nums.dims[1], countSlots = counts.dims[1], denN = dens.dims[1];
    const result: Reading[] = [];
    for (let i = 0; i < crops.length; i++) {
      const nl = (nums.data as Float32Array).subarray(i * numSlots * DIGIT_CLASSES, (i + 1) * numSlots * DIGIT_CLASSES);
      const dl = (dens.data as Float32Array).subarray(i * denN, (i + 1) * denN);
      const cl = (counts.data as Float32Array).subarray(i * countSlots * DIGIT_CLASSES, (i + 1) * countSlots * DIGIT_CLASSES);
      const [numerator, pNumerator] = decodeDigits(softmax(nl, DIGIT_CLASSES), numSlots);
      const pDen = softmax(dl, denN);
      let best = 0;
      for (let k = 1; k < denN; k++) if (pDen[k] > pDen[best]) best = k;
      const [count, pCount] = decodeDigits(softmax(cl, DIGIT_CLASSES), countSlots);
      result.push({ numerator, denominator: DENOMINATORS[best] || null, count, probabilityTimeSignature: pNumerator * pDen[best], probabilityCount: pCount });
    }
    return result;
  }
}

const BARLINE = /^(barline|doublebarline|bolddoublebarline|repeatStart|repeatEnd|repeatEndStart)$/;
const isBarline = (s: EncodedSymbol) => BARLINE.test(s.rhythm);
const isTimed = (s: EncodedSymbol) => (s.rhythm.startsWith('note') || s.rhythm.startsWith('rest')) && !s.rhythm.includes('G');

function measuresOf(symbols: EncodedSymbol[]): number[][] {
  const measures: number[][] = [[]];
  symbols.forEach((s, i) => {
    if (isBarline(s)) {
      if (measures[measures.length - 1].some((j) => isTimed(symbols[j]))) measures.push([]);
    } else measures[measures.length - 1].push(i);
  });
  return measures.filter((m) => m.some((j) => isTimed(symbols[j])));
}

function symbolX(s: EncodedSymbol): number | null {
  if (!s.coordinates) return null;
  const x = s.coordinates[0];
  return s.coordinates.length < 2 || Number.isNaN(x) ? null : x;
}

function staffExtent(gray: Image, lines: StaffLines): [number, number] {
  const binary = binarize(gray);
  const rows = Array.from({ length: 5 }, (_, i) => pyRound(lines.top + i * lines.unit));
  const w = gray.w;
  const hasLines = new Uint8Array(w);
  for (let x = 0; x < w; x++) {
    let n = 0;
    // binary[rows]: numpy wraps negative rows and fails past the end
    for (const r of rows) n += binary[((r % gray.h) + gray.h) % gray.h * w + x];
    hasLines[x] = n >= 3 ? 1 : 0;
  }
  const k = Math.max(1, pyRound(lines.unit));
  const cv = getCv();
  const src = new cv.Mat(1, w, cv.CV_8UC1), dst = new cv.Mat(), kernel = cv.Mat.ones(1, k, cv.CV_8U);
  let closed: Uint8Array;
  try {
    src.data.set(hasLines);
    cv.morphologyEx(src, dst, cv.MORPH_CLOSE, kernel);
    closed = new Uint8Array(dst.data);
  } finally { src.delete(); dst.delete(); kernel.delete(); }
  let first = -1, last = -1;
  for (let x = 0; x < w; x++) if (closed[x]) { if (first < 0) first = x; last = x; }
  return first < 0 ? [0, w] : [first, last];
}

function intervalsOf(barlines: number[], lines: StaffLines, extent: [number, number]): [number, number][] {
  const [start, end] = extent;
  const bounds = barlines.filter((b) => start + 4 * lines.unit < b && b < end - 2 * lines.unit);
  const a = [start, ...bounds], b = [...bounds, end];
  return a.map((v, i): [number, number] => [v, b[i]]).filter(([x, y]) => y - x > 2 * lines.unit);
}

export function measureIntervals(gray: Image, lines: StaffLines, barlines: number[], measureCount: number, startsWithBarline: boolean): [[number, number][], boolean] {
  let intervals = intervalsOf([...barlines].sort((a, b) => a - b), lines, staffExtent(gray, lines));
  if (startsWithBarline) intervals = intervals.slice(1);
  return [intervals, intervals.length === measureCount];
}

function measureBounds(measureNo: number, x: number | null, intervals: [number, number][], matches: boolean): [number, number] | null {
  if (matches) return intervals[measureNo];
  if (x === null) return null;
  for (const [a, b] of intervals) if (a <= x && x <= b) return [a, b];
  return null;
}

function measureLength(symbols: EncodedSymbol[], measure: number[]): Fraction {
  let s = new Fraction(0, 1);
  for (const i of measure) if (isTimed(symbols[i])) s = s.add(symbols[i].getDuration().fraction);
  return s;
}

const isMultirest = (r: string) => r.startsWith('rest_') && r.endsWith('m');

function fullMeasureRest(symbols: EncodedSymbol[], measure: number[], typical: Fraction | null): number | null {
  const timed = measure.filter((i) => isTimed(symbols[i]));
  if (!timed.length || !timed.every((i) => symbols[i].rhythm.startsWith('rest'))) return null;
  const multi = timed.filter((i) => isMultirest(symbols[i].rhythm));
  if (multi.length) return multi[0];
  let longest = timed[0];
  for (const i of timed) if (symbols[i].getDuration().fraction.gt(symbols[longest].getDuration().fraction)) longest = i;
  const d = symbols[longest].getDuration().fraction;
  if (d.ge(new Fraction(1, 2)) || (typical !== null && d.ge(typical))) return longest;
  return null;
}

function contentStart(symbols: EncodedSymbol[], measure: number[], start: number, lines: StaffLines): number {
  const xs: number[] = [];
  for (const i of measure) {
    const r = symbols[i].rhythm;
    if (!(r.startsWith('clef') || r.startsWith('keySignature') || r.startsWith('timeSignature'))) continue;
    const x = symbolX(symbols[i]);
    if (x !== null && x > start) xs.push(x);
  }
  return xs.length ? Math.max(...xs) + 1.5 * lines.unit : start;
}

function startsWithBarline(symbols: EncodedSymbol[]): boolean {
  for (const s of symbols) {
    if (isTimed(s)) return false;
    if (isBarline(s)) return true;
  }
  return false;
}

/**
 * Adds the numerator to time signatures and turns a rest with a number above it into a multi-measure rest.
 * The staff and its bar lines must be in the coordinates of the staff image.
 */
export async function readNumbers(reader: NumberReader | null, image: Image, symbols: EncodedSymbol[], staff: Staff): Promise<EncodedSymbol[]> {
  const gray = image.c === 3 ? cvtGray(getCv(), image) : image;
  const lines = staffLines(staff, gray.h);
  if (!lines || !reader) return symbols;
  const timeSignatures: [EncodedSymbol, number][] = [];
  for (const s of symbols) {
    if (!s.rhythm.startsWith('timeSignature/')) continue;
    const x = symbolX(s);
    if (x !== null) timeSignatures.push([s, x]);
  }
  const tsReadings = await reader.read(timeSignatures.map(([, x]) => cropAt(gray, x, lines)));
  timeSignatures.forEach(([s], i) => {
    const r = tsReadings[i];
    if (r.numerator && r.denominator !== null && READ_DENOMINATORS.includes(r.denominator) && r.probabilityTimeSignature >= minProbability) {
      s.rhythm = `timeSignature${r.numerator}/${r.denominator}`;
    }
  });

  if (staff.isGrandstaff) return symbols;
  const measures = measuresOf(symbols);
  const barlines = staff.symbols.filter((s) => s instanceof BarLine).map((s) => s.center[0]);
  const [intervals, matches] = measureIntervals(gray, lines, barlines, measures.length, startsWithBarline(symbols));
  const lengths = measures.filter((m) => m.filter((i) => isTimed(symbols[i])).length > 1).map((m) => measureLength(symbols, m));
  const sorted = [...lengths].sort((a, b) => a.cmp(b));
  const typical = sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
  const rests: [number, EncodedSymbol, [number, number] | null][] = [];
  const others = new Map<EncodedSymbol, number[]>();
  measures.forEach((measure, measureNo) => {
    const restIndex = fullMeasureRest(symbols, measure, typical);
    if (restIndex === null) return;
    const rest = symbols[restIndex];
    let bounds = measureBounds(measureNo, symbolX(rest), intervals, matches);
    if (bounds) bounds = [contentStart(symbols, measure, bounds[0], lines), bounds[1]];
    rests.push([measureNo, rest, bounds]);
    others.set(rest, measure.filter((i) => i !== restIndex && (symbols[i].rhythm.startsWith('rest') || symbols[i].rhythm.startsWith('chord'))));
  });
  // Bounds compare by value, as tuples do in Python
  const key = (b: [number, number] | null) => (b ? `${b[0]},${b[1]}` : 'none');
  const allBounds = rests.map(([, , b]) => key(b));
  const readable = rests.filter(([, , b]) => b !== null && (matches || allBounds.filter((k) => k === key(b)).length === 1));
  const readings = await reader.read(readable.map(([, , b]) => cropAt(gray, (b![0] + b![1]) / 2, lines)));
  const numbers = new Map<EncodedSymbol, number | null>();
  readable.forEach(([, rest], i) => { if (readings[i].probabilityCount >= minProbability) numbers.set(rest, readings[i].count); });
  const dropped = new Set<number>();
  for (const [, rest] of rests) {
    let number = numbers.has(rest) ? numbers.get(rest)! : null;
    if (number === null || number < 1) {
      if (isMultirest(rest.rhythm)) number = 1;
      else continue;
    }
    for (const i of others.get(rest)!) dropped.add(i);
    if (number === 1) {
      rest.rhythm = 'measureRest';
      rest.pitch = rest.lift = rest.articulation = rest.slur = nonote;
    } else rest.rhythm = `rest_${number}m`;
  }
  return symbols.filter((_, i) => !dropped.has(i));
}
