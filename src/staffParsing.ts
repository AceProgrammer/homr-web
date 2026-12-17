// Port of homr/staff_parsing.py: cuts each staff out of the page, straightens it and puts it on the
// transformer's canvas, then reads the staffs voice by voice.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import * as constants from './constants';
import { type Image, getCv, newImage, pyRound } from './image';
import { cropImageAndReturnNewTop } from './imageUtils';
import { type MultiStaff, type Staff } from './model';
import { type NumberReader, readNumbers } from './numberRecognition';
import { type Point, type PointMapping, chain, identity, undoCrop, undoResize } from './pointMapping';
import { cvResize } from './segnet';
import { type StaffDewarping, dewarpStaffImage } from './staffDewarping';
import { StaffRegions } from './staffRegions';
import { layoutOf } from './systemRepair';
import { restoreUnmarkedTriplets } from './tripletRestoration';
import { EncodedSymbol, nonote, removeDuplicatedSymbols } from './vocabulary';

export const trOmrMaxHeight = 256;
export const trOmrMaxWidth = 1280;

/** [width, height] that fits the transformer's canvas with the same aspect ratio. */
export function getTrOmrCanvasSize(height: number, width: number, marginTop = 0, marginBottom = 0): [number, number] {
  const maxH = trOmrMaxHeight - marginTop - marginBottom;
  const ratio = maxH / trOmrMaxWidth;
  if (height / width > ratio) return [Math.trunc((width / height) * maxH), maxH];
  return [trOmrMaxWidth, Math.trunc((height / width) * trOmrMaxWidth)];
}

export function canvasYOffset(resizedHeight: number, marginTop = 0, marginBottom = 0): number {
  const maxH = trOmrMaxHeight - marginTop - marginBottom;
  return Math.floor((maxH - resizedHeight) / 2) + marginTop;
}

/** Resizes a gray image to [w, h] and puts it on a white canvas of the transformer's size. */
export function centerImageOnCanvas(image: Image, size: [number, number], marginTop = 0, marginBottom = 0): Image {
  const resized = cvResize(getCv(), image, size[0], size[1]);
  const out = newImage(trOmrMaxWidth, trOmrMaxHeight, 1, 255);
  const y0 = canvasYOffset(resized.h, marginTop, marginBottom);
  for (let y = 0; y < resized.h; y++) {
    const ty = y0 + y;
    if (ty < 0 || ty >= trOmrMaxHeight) continue;
    out.data.set(resized.data.subarray(y * resized.w, y * resized.w + Math.min(resized.w, trOmrMaxWidth)), ty * trOmrMaxWidth);
  }
  return out;
}

/** Whitens large dark blobs that touch the edge of the staff image (page edges, neighbours). Changes gray. */
export function removeBlackContoursAtEdgesOfImage(gray: Image, unitSize: number): Image {
  const cv = getCv();
  const n = gray.w * gray.h;
  const thresh = new Uint8Array(n);
  for (let i = 0; i < n; i++) thresh[i] = gray.data[i] > 97 ? 0 : 255;
  const m = new cv.Mat(gray.h, gray.w, cv.CV_8UC1);
  m.data.set(thresh);
  const contours = new cv.MatVector(), hierarchy = new cv.Mat();
  cv.findContours(m, contours, hierarchy, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);
  const threshold = constants.blackSpotRemovalThreshold(unitSize);
  const rects: [number, number, number, number][] = [];
  for (let i = 0; i < contours.size(); i++) {
    const c = contours.get(i);
    const r = cv.boundingRect(c);
    c.delete();
    rects.push([r.x, r.y, r.width, r.height]);
  }
  m.delete(); contours.delete(); hierarchy.delete();
  for (const [x, y, w, h] of rects) {
    if (w < threshold || h < threshold) continue;
    if (!(x === 0 || y === 0 || x + w === gray.w || y + h === gray.h)) continue;
    let s = 0;
    for (let yy = y; yy < y + h; yy++) for (let xx = x; xx < x + w; xx++) s += thresh[yy * gray.w + xx];
    if (s / (w * h) < 127) continue;
    for (let yy = y; yy < y + h; yy++) gray.data.fill(255, yy * gray.w + x, yy * gray.w + x + w);
  }
  return gray;
}

/** [x_min, y_min, x_max, y_max] of the page around a staff, up to its neighbours. */
export function calculateRegion(staff: Staff, regions: StaffRegions): [number, number, number, number] {
  const u = staff.averageUnitSize;
  const xMin = staff.minX - 2 * u, xMax = staff.maxX + 2 * u;
  const yMin = Math.max(staff.minY - 4 * u, regions.startOfClosestStaffAbove(staff));
  const yMax = Math.min(staff.maxY + 4 * u, regions.startOfClosestStaffBelow(staff));
  return [Math.trunc(xMin), Math.trunc(yMin), Math.trunc(xMax), Math.trunc(yMax)];
}

export interface PreparedStaff {
  /** The staff on the transformer's canvas (gray, 1280 x 256). */
  image: Image;
  /** The staff in the coordinates of that image. */
  staff: Staff;
  /** From the canvas back to the page. */
  toPage: PointMapping;
  /** Kept for checking against homr. */
  dewarp: StaffDewarping;
  region: number[];
  crop1: Image;
  straight: Image;
}

export function prepareStaffImage(staff: Staff, page: Image, regions: StaffRegions): PreparedStaff {
  const region = calculateRegion(staff, regions);
  const dims = getTrOmrCanvasSize(Math.trunc(region[3] - region[1]), Math.trunc(region[2] - region[0]));
  const sf = dims[1] / (region[3] - region[1]);
  const scaled = cvResize(getCv(), page, Math.trunc(page.w * sf), Math.trunc(page.h * sf));
  const undoScaling = undoResize(page.w, page.h, scaled.w, scaled.h);
  const r = region.map((v) => pyRound(v * sf));
  const [crop1, tl1] = cropImageAndReturnNewTop(scaled, r[0] - 10, r[1] - 50, r[2] + 10, r[3] + 50);
  const undoCrop1 = undoCrop(tl1[0], tl1[1]);
  const step2 = [r[0] - tl1[0], r[1] - tl1[1], r[2] - tl1[0], r[3] - tl1[1]];
  const tl = [tl1[0] / sf, tl1[1] / sf];
  const scaledStaff = staff.transformCoordinates(([x, y]) => [(x - tl[0]) * sf, (y - tl[1]) * sf]);
  const dewarp = dewarpStaffImage(crop1, scaledStaff);
  const straight = dewarp.dewarp(crop1);
  const [crop2, tl2] = cropImageAndReturnNewTop(straight, step2[0], step2[1], step2[2], step2[3]);
  const cleaned = removeBlackContoursAtEdgesOfImage(crop2, scaledStaff.averageUnitSize);
  const bw = cleaned.w, bh = cleaned.h;
  const image = centerImageOnCanvas(cleaned, dims);
  const off = canvasYOffset(dims[1]);
  const toPage = chain(
    undoCrop(0, -off),
    undoResize(bw, bh, dims[0], dims[1]),
    undoCrop(tl2[0], tl2[1]),
    (p) => dewarp.undewarpPoint(p),
    undoCrop1,
    undoScaling,
  );
  const sx = dims[0] / bw, sy = dims[1] / bh;
  const toStaffImage = (p: Point): Point => {
    const [x, y] = dewarp.dewarpPoint(p);
    return [(x - tl2[0]) * sx, (y - tl2[1]) * sy + off];
  };
  return { image, staff: scaledStaff.transformCoordinates(toStaffImage), toPage, dewarp, region, crop1, straight };
}

/** The staffs of a system that hold voice v, read across systems where some hide staffs. */
function slotsInLayout(row: string, layout: string): number[] | null {
  const matches: number[][] = [];
  const pick = (start: number, chosen: number[]) => {
    if (chosen.length === row.length) {
      if (chosen.every((slot, i) => layout[slot] === row[i])) matches.push(chosen.slice());
      return;
    }
    for (let s = start; s < layout.length; s++) { chosen.push(s); pick(s + 1, chosen); chosen.pop(); }
  };
  pick(0, []);
  return matches.length === 1 ? matches[0] : null;
}

function assignParts(rows: MultiStaff[]): number[][] | null {
  const layouts = [...new Set(rows.map(layoutOf))];
  const maxLen = Math.max(...layouts.map((l) => l.length));
  const largest = layouts.filter((l) => l.length === maxLen);
  if (largest.length > 1) return null;
  const result: number[][] = [];
  for (const row of rows) {
    const slots = slotsInLayout(layoutOf(row), largest[0]);
    if (!slots) return null;
    result.push(slots);
  }
  return result;
}

export interface StaffJob { staffIndex: number; voice: number; staff: Staff }

/** The rows as parse_staffs reads them, the staffs in reading order, and the parts of each row. */
export function planStaffs(rows: MultiStaff[]): { rows: MultiStaff[]; parts: number[][]; layout: string; jobs: StaffJob[] } {
  let parts = rows.map((r) => r.staffs.map((_, i) => i));
  if (new Set(rows.map((r) => r.staffs.length)).size > 1) {
    const assigned = assignParts(rows);
    if (!assigned) {
      rows = rows.flatMap((r) => r.breakApart());
      parts = rows.map(() => [0]);
    } else parts = assigned;
  }
  const voices = Math.max(...rows.map((r) => r.staffs.length));
  const layout = layoutOf(rows.find((r) => r.staffs.length === voices)!);
  const jobs: StaffJob[] = [];
  for (let voice = 0; voice < voices; voice++) {
    rows.forEach((row, staffIndex) => {
      if (!parts[staffIndex].includes(voice)) return;
      jobs.push({ staffIndex, voice, staff: row.staffs[parts[staffIndex].indexOf(voice)] });
    });
  }
  return { rows, parts, layout, jobs };
}

// ---- Reading the staffs: parse_staff_image and the rest of parse_staffs ----

/** Reads the symbols of one staff image (the transformer, with parse_staff_tromr's filter). */
export type StaffTokenReader = (image: Image, staff: Staff, job: StaffJob) => Promise<EncodedSymbol[]>;

function symbolCenter(s: EncodedSymbol): [number, number] | null {
  if (!s.coordinates || s.rhythm.startsWith('chord')) return null;
  const [x, y] = s.coordinates;
  if (s.coordinates.length < 2 || Number.isNaN(x) || Number.isNaN(y)) return null;
  return [x, y];
}

/** parse_staff_image: prepares the staff, reads it, reads its numbers and maps the symbols back to the image. */
export async function parseStaffImage(job: StaffJob, page: Image, regions: StaffRegions, readTokens: StaffTokenReader, numbers: NumberReader | null, pageToInputImage: PointMapping = identity): Promise<EncodedSymbol[]> {
  const prep = prepareStaffImage(job.staff, page, regions);
  let result = await readTokens(prep.image, prep.staff, job);
  result = await readNumbers(numbers, prep.image, result, prep.staff);
  for (const s of result) {
    const c = symbolCenter(s);
    if (c) s.imageCoordinates = pageToInputImage(prep.toPage(c)) as [number, number];
  }
  return result;
}

/** The clefs, keys or time signatures (by prefix) before the first note or rest, with the chord tokens joining them. */
function leadingSigns(symbols: EncodedSymbol[], prefixes: string[]): EncodedSymbol[] {
  const starts = (s: EncodedSymbol) => prefixes.some((p) => s.rhythm.startsWith(p));
  const result: EncodedSymbol[] = [];
  for (const s of symbols) {
    if (['note', 'rest', 'measureRest'].some((p) => s.rhythm.startsWith(p)) || s.rhythm.includes('barline')) break;
    if (starts(s)) {
      const last = result[result.length - 1];
      if (last && starts(last) && [last, s].some((r) => r.rhythm.startsWith('clef'))) result.push(new EncodedSymbol('chord'));
      result.push(s);
    }
  }
  return result;
}

/** Rests for a staff that a system hides: one per measure of a shown staff, with the same bar lines. */
function measureRestsLike(symbols: EncodedSymbol[], isGrandstaff: boolean, clefs: EncodedSymbol[] | null): EncodedSymbol[] {
  const positions = isGrandstaff ? ['upper', 'lower'] : ['upper'];
  const result: EncodedSymbol[] = [...(clefs ?? [])];
  result.push(...leadingSigns(symbols, ['keySignature', 'timeSignature']).filter((s) => s.rhythm !== 'chord'));
  let inMeasure = false;
  for (const s of symbols) {
    if ((s.rhythm.startsWith('note') || s.rhythm.startsWith('rest')) && !inMeasure) {
      positions.forEach((position, i) => {
        if (i > 0) result.push(new EncodedSymbol('chord'));
        result.push(new EncodedSymbol('measureRest', nonote, nonote, nonote, nonote, position));
      });
      inMeasure = true;
    } else if (s.rhythm.includes('barline') || s.rhythm.includes('repeat')) {
      result.push(new EncodedSymbol(s.rhythm));
      inMeasure = false;
    }
  }
  return result;
}

const cleanUpVoice = (symbols: EncodedSymbol[]) => restoreUnmarkedTriplets(removeDuplicatedSymbols(symbols));

/** parse_staffs: reads every staff in voice order and joins each voice across the systems of the page. */
export async function parseStaffs(rows: MultiStaff[], page: Image, readTokens: StaffTokenReader, numbers: NumberReader | null, pageToInputImage: PointMapping = identity, onStaff?: (done: number, total: number) => void): Promise<EncodedSymbol[][]> {
  const plan = planStaffs(rows);
  const regions = new StaffRegions(plan.rows);
  const voices = Math.max(...plan.rows.map((r) => r.staffs.length));
  const results = new Map<string, EncodedSymbol[]>();
  const key = (staffIndex: number, voice: number) => `${staffIndex},${voice}`;
  for (const [n, job] of plan.jobs.entries()) {
    const r = await parseStaffImage(job, page, regions, readTokens, numbers, pageToInputImage);
    onStaff?.(n + 1, plan.jobs.length);
    if (r.length) results.set(key(job.staffIndex, job.voice), r);
  }
  // sorted(results): by staff index, then voice
  const sortedKeys = [...results.keys()].map((k) => k.split(',').map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out: EncodedSymbol[][] = [];
  for (let voice = 0; voice < voices; voice++) {
    const forVoice: EncodedSymbol[] = [];
    plan.parts.forEach((slots, staffIndex) => {
      let symbols = results.get(key(staffIndex, voice)) ?? null;
      const shown = slots.filter((v) => results.has(key(staffIndex, v))).map((v) => results.get(key(staffIndex, v))!);
      if (!slots.includes(voice) && shown.length > 0) {
        const first = sortedKeys.find(([, v]) => v === voice);
        const clefs = first ? leadingSigns(results.get(key(first[0], first[1]))!, ['clef']) : null;
        symbols = measureRestsLike(shown[0], plan.layout[voice] === '1', clefs);
      }
      if (symbols === null) return;
      forVoice.push(...symbols, new EncodedSymbol('newline'));
    });
    out.push(cleanUpVoice(forVoice));
  }
  return out;
}
