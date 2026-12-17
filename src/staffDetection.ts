// Port of homr/staff_detection.py: finds the staffs from the staff line fragments.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type Poly, RotatedBoundingBox, concatPolys, createRotatedBoundingBox, minAreaRect } from './boxes';
import * as constants from './constants';
import { type Image, pyRound } from './image';
import { findPeaks } from './findPeaks';
import { Staff, StaffPoint } from './model';
import * as np from './np';

/** A half open integer range, as Python's range with step 1. */
export interface Range { start: number; stop: number }

const keysOf = (fs: RotatedBoundingBox[]): Set<string> => new Set(fs.map((f) => f.key));
const isSubset = (a: Set<string>, b: Set<string>): boolean => { for (const k of a) if (!b.has(k)) return false; return true; };

export class StaffLineSegment {
  staffFragments: RotatedBoundingBox[];
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  constructor(public debugId: number, fragments: RotatedBoundingBox[]) {
    this.staffFragments = fragments.slice().sort((a, b) => a.box[0][0] - b.box[0][0]);
    this.minX = Math.min(...fragments.map((l) => l.center[0] - l.size[0] / 2));
    this.maxX = Math.max(...fragments.map((l) => l.center[0] + l.size[0] / 2));
    this.minY = Math.min(...fragments.map((l) => l.center[1] - l.size[1] / 2));
    this.maxY = Math.max(...fragments.map((l) => l.center[1] + l.size[1] / 2));
  }

  merge(other: StaffLineSegment): StaffLineSegment {
    const lines = this.staffFragments.slice();
    const known = keysOf(lines);
    for (const f of other.staffFragments) if (!known.has(f.key)) { lines.push(f); known.add(f.key); }
    return new StaffLineSegment(this.debugId, lines);
  }

  getAt(x: number): RotatedBoundingBox | null {
    const t = constants.staffLineSegmentXTolerance;
    for (const f of this.staffFragments) if (x >= f.center[0] - f.size[0] / 2 - t && x <= f.center[0] + f.size[0] / 2 + t) return f;
    return null;
  }
}

export class StaffAnchor {
  unitSizes: number[];
  averageUnitSize: number;
  maxY: number;
  minY: number;
  zone: Range;
  constructor(public staffLines: StaffLineSegment[], public symbol: RotatedBoundingBox) {
    const ys = staffLines.map((l) => l.staffFragments[0].getCenterExtrapolated(symbol.center[0])).sort((a, b) => a - b);
    const deltas: number[] = [];
    for (let i = 1; i < ys.length; i++) deltas.push(Math.abs(ys[i] - ys[i - 1]));
    this.unitSizes = deltas;
    this.averageUnitSize = deltas.length ? np.mean(deltas) : 0;
    this.maxY = Math.max(...staffLines.map((l) => l.maxY));
    this.minY = Math.min(...staffLines.map((l) => l.minY));
    const ledger = 5;
    this.zone = { start: Math.trunc(this.minY - ledger * this.averageUnitSize), stop: Math.trunc(this.maxY + ledger * this.averageUnitSize) };
  }
}

function allContours(lines: StaffLineSegment[]): Poly {
  return concatPolys(lines.flatMap((l) => l.staffFragments.map((f) => f.contours)));
}

export class RawStaff extends RotatedBoundingBox {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  constructor(public staffId: number, public lines: StaffLineSegment[], public anchors: StaffAnchor[]) {
    const contours = allContours(lines);
    super(minAreaRect(contours), contours, staffId);
    this.minX = this.center[0] - this.size[0] / 2;
    this.maxX = this.center[0] + this.size[0] / 2;
    this.minY = this.center[1] - this.size[1] / 2;
    this.maxY = this.center[1] + this.size[1] / 2;
  }

  merge(other: RawStaff): RawStaff {
    return new RawStaff(this.staffId, this.lines.map((l, i) => other.lines[i].merge(l)), [...this.anchors, ...other.anchors]);
  }
}

class StaffDraft {
  constructor(public staffId: number, public lines: StaffLineSegment[], public anchors: StaffAnchor[]) {}
  merge(other: StaffDraft): StaffDraft {
    return new StaffDraft(this.staffId, this.lines.map((l, i) => other.lines[i].merge(l)), [...this.anchors, ...other.anchors]);
  }
}

function getStaffForAnchor(anchor: StaffAnchor, staffs: StaffDraft[]): StaffDraft | null {
  for (const staff of staffs) {
    for (let i = 0; i < anchor.staffLines.length; i++) {
      if (isSubset(keysOf(anchor.staffLines[i].staffFragments), keysOf(staff.lines[i].staffFragments))) return staff;
    }
  }
  return null;
}

export function findRawStaffsByConnectingLineFragments(anchors: StaffAnchor[], fragments: RotatedBoundingBox[]): RawStaff[] {
  let staffs: StaffDraft[] = [];
  let staffId = 0;
  for (const anchor of anchors) {
    const existing = getStaffForAnchor(anchor, staffs);
    const inZone = fragments.filter((f) => f.center[1] >= anchor.zone.start && f.center[1] <= anchor.zone.stop);
    const connected = connectStaffLines(inZone, anchor.averageUnitSize);
    const staffLines: StaffLineSegment[] = [];
    for (const anchorLine of anchor.staffLines) {
      const req = keysOf(anchorLine.staffFragments);
      const matching = connected.filter((l) => isSubset(req, keysOf(l.staffFragments)));
      if (matching.length === 1) staffLines.push(...matching);
      else staffLines.push(anchorLine);
    }
    if (existing) {
      staffs = staffs.filter((s) => s !== existing);
      staffs.push(existing.merge(new StaffDraft(staffId, staffLines, [anchor])));
    } else {
      staffs.push(new StaffDraft(staffId, staffLines, [anchor]));
    }
    staffId++;
  }
  return staffs.map((s) => new RawStaff(s.staffId, s.lines, s.anchors));
}

export function removeDuplicateStaffs(staffs: RawStaff[]): RawStaff[] {
  let result: RawStaff[] = [];
  for (const staff of staffs) {
    const overlapping = result.filter((o) => staff.isOverlapping(o));
    if (!overlapping.length) { result.push(staff); continue; }
    if (overlapping.length >= 2) continue;
    if (overlapping[0].anchors.length < staff.anchors.length) {
      result = result.filter((s) => !s.equals(overlapping[0]));
      result.push(staff);
    }
  }
  return result;
}

/** True if most columns between the staffs have ink. */
function gapHasInk(left: RawStaff, right: RawStaff, ink: Image): boolean {
  const x0 = Math.max(Math.trunc(left.maxX), 0), x1 = Math.trunc(right.minX);
  const y0 = Math.max(Math.trunc(Math.min(left.minY, right.minY)), 0);
  const y1 = Math.trunc(Math.max(left.maxY, right.maxY));
  if (x1 <= x0) return true;
  const xa = Math.min(x0, ink.w), xb = Math.min(x1, ink.w), ya = Math.min(y0, ink.h), yb = Math.max(ya, Math.min(y1, ink.h));
  const cols = xb - xa;
  if (cols <= 0) return false;
  let withInk = 0;
  for (let x = xa; x < xb; x++) {
    for (let y = ya; y < yb; y++) if (ink.data[y * ink.w + x] > 0) { withInk++; break; }
  }
  return withInk / cols >= 0.5;
}

function continues(left: RawStaff, right: RawStaff): boolean {
  const anchors = [...left.anchors, ...right.anchors];
  const unit = np.mean(anchors.map((a) => a.averageUnitSize));
  const gap = right.minX - left.maxX;
  if (unit <= 0 || gap < 0 || gap > 15 * unit) return false;
  let lineUp = 0;
  for (let i = 0; i < left.lines.length; i++) {
    const ll = left.lines[i], rl = right.lines[i];
    const ly = ll.staffFragments[ll.staffFragments.length - 1].getCenterExtrapolated(ll.maxX);
    const ry = rl.staffFragments[0].getCenterExtrapolated(rl.minX);
    if (Math.abs(ly - ry) <= unit / 2) lineUp++;
  }
  return lineUp >= constants.numberOfLinesOnAStaff - 1;
}

export function mergeStaffsInSameRow(staffs: RawStaff[], ink?: Image): RawStaff[] {
  const result = staffs.slice().sort((a, b) => a.minX - b.minX);
  let i = 0;
  while (i < result.length) {
    const right = result.slice(i + 1).find((o) => continues(result[i], o) && (!ink || gapHasInk(result[i], o, ink)));
    if (!right) { i++; continue; }
    const merged = result[i].merge(right);
    result.splice(result.findIndex((s) => s.equals(right)), 1);
    result[i] = merged;
  }
  return result;
}

export function connectStaffLines(lines: RotatedBoundingBox[], unitSize: number): StaffLineSegment[] {
  // Sorted right to left (stable, as Python's sorted(..., reverse=True)), popped from the end
  const todo = lines.map((l, i) => [l, i] as const).sort((a, b) => b[0].bottomLeft[0] - a[0].bottomLeft[0] || a[1] - b[1]).map((p) => p[0]);
  const result: RotatedBoundingBox[][] = [];
  let active: RotatedBoundingBox[][] = [];
  let lastCleanup = 0;
  while (todo.length) {
    const cur = todo.pop()!;
    const x = cur.bottomLeft[0];
    if (x - lastCleanup > constants.maxLineGapSize(unitSize)) {
      active = active.filter((item) => x - item[item.length - 1].bottomRight[0] < constants.maxLineGapSize(unitSize));
      lastCleanup = x;
    }
    if (cur.box[1][0] < constants.isShortLine(unitSize)) continue;
    let connected = false;
    for (const line of active) {
      if (line[line.length - 1].isOverlappingExtrapolated(cur, unitSize)) { line.push(cur); connected = true; }
    }
    if (!connected) { const l = [cur]; result.push(l); active.push(l); }
  }
  return result
    .slice()
    .sort((a, b) => a[0].box[0][1] - b[0].box[0][1])
    .map((l, i) => new StaffLineSegment(i, l));
}

function extrapolatedLineY(line: StaffLineSegment, x: number): number {
  return (line.getAt(x) ?? line.staffFragments[0]).getCenterExtrapolated(x);
}

export function areLinesCrossing(lines: StaffLineSegment[]): boolean {
  for (let i = 0; i < lines.length; i++) {
    for (let j = i + 1; j < lines.length; j++) {
      const a = Math.max(lines[i].minX, lines[j].minX), b = Math.min(lines[i].maxX, lines[j].maxX);
      if (a >= b) continue;
      const ds = extrapolatedLineY(lines[i], a) - extrapolatedLineY(lines[j], a);
      const de = extrapolatedLineY(lines[i], b) - extrapolatedLineY(lines[j], b);
      if (ds === 0 || de === 0 || ds > 0 !== de > 0) return true;
    }
  }
  return false;
}

export function areLinesParallel(lines: StaffLineSegment[], unitSize: number): boolean {
  const frags = lines.flatMap((l) => l.staffFragments);
  if (!frags.length) return false;
  const avg = np.mean(frags.map((f) => f.angle));
  for (const f of frags) {
    if (Math.abs(f.angle - avg) > constants.maxAngleForLinesToBeParallel && f.size[0] > constants.isShortConnectedLine(unitSize)) return false;
  }
  return true;
}

function beginsOrEndsOnOneStaffLine(line: RotatedBoundingBox, staffLines: StaffLineSegment[], unitSize: number): boolean {
  for (const sl of staffLines) {
    const f = sl.getAt(line.center[0]);
    if (!f) continue;
    if (Math.abs(f.getCenterExtrapolated(line.center[0]) - line.center[1]) < unitSize) return true;
  }
  return false;
}

/** TouchFilter of homr: a quick check before the exact one, with +1 as margin for rounding. */
function mightTouch(a: RotatedBoundingBox, b: RotatedBoundingBox): boolean {
  const d = Math.hypot(a.box[0][0] - b.box[0][0], a.box[0][1] - b.box[0][1]);
  return d <= Math.max(...a.box[1]) + Math.max(...b.box[1]) + 1;
}

export function findStaffAnchors(staffLines: RotatedBoundingBox[], anchorSymbols: RotatedBoundingBox[], areClefs = false): StaffAnchor[] {
  const result: StaffAnchor[] = [];
  for (const center of anchorSymbols) {
    const shifts = areClefs ? [-10, 0, 10, 30, 60, 80] : [-10, -5, 0, 5, 10];
    const adjacent = shifts.map((d) => (d === 0 ? center : center.moveToXHorizontalBy(d)));
    for (const symbol of adjacent) {
      const est = pyRound(symbol.size[1] / (constants.numberOfLinesOnAStaff - 1));
      const thick = symbol.makeBoxTaller(est);
      const overlapping = staffLines.filter((l) => mightTouch(l, thick) && l.isIntersecting(thick));
      let connected = connectStaffLines(overlapping, est);
      if (connected.length > constants.numberOfLinesOnAStaff) connected = connected.filter((l) => l.maxX - l.minX > constants.isShortConnectedLine(est));
      if (connected.length !== constants.numberOfLinesOnAStaff) continue;
      if (!areLinesParallel(connected, est)) continue;
      if (areLinesCrossing(connected)) continue;
      if (!areClefs && !beginsOrEndsOnOneStaffLine(symbol, connected, est)) continue;
      result.push(new StaffAnchor(connected, symbol));
    }
  }
  return result;
}

function* resampleStaffSegment(anchor: StaffAnchor, staff: RawStaff, axis: number[]): Generator<StaffPoint> {
  const ax = anchor.symbol.center[0];
  const frags = anchor.staffLines.map((l) => l.staffFragments[0]);
  let previous = new StaffPoint(ax, frags.map((l) => l.getCenterExtrapolated(ax)), np.mean(frags.map((l) => l.angle)));
  for (const x of axis) {
    const lines = staff.lines.map((l) => l.getAt(x));
    const centers: (number | null)[] = lines.map((l) => (l ? l.getCenterExtrapolated(x) : null));
    const values = centers.filter((c): c is number => c !== null);
    if (centers.every((c) => c === null)) continue;
    const deltas = np.diff(values);
    deltas.forEach((d, i) => { if (d < 0.5 * anchor.averageUnitSize) { centers[i] = null; centers[i + 1] = null; } });
    previous.y.forEach((py, i) => {
      const c = centers[i];
      if (c !== null && c !== undefined && Math.abs(c - py) > 0.5 * anchor.averageUnitSize) centers[i] = null;
    });
    let prev = -1;
    const n = centers.length;
    const order = [...np.range(0, n), ...np.range(n - 1, -1, -1)];
    for (const i of order) {
      if (centers[i] !== null) prev = i;
      else if (prev >= 0) {
        const c = centers[prev];
        if (c !== null) centers[i] = c + anchor.averageUnitSize * (i - prev);
      }
    }
    if (centers.some((c) => c === null)) continue;
    const angle = np.mean(lines.filter((l): l is RotatedBoundingBox => l !== null).map((l) => l.angle));
    previous = new StaffPoint(x, centers as number[], angle);
    yield previous;
  }
}

function resampleStaff(staff: RawStaff): Staff {
  const anchors = staff.anchors.slice().sort((a, b) => a.symbol.center[0] - b.symbol.center[0]);
  const density = 10;
  const toDensity = (x: number): number => Math.trunc(pyRound(x / density)) * density;
  const start = Math.floor(staff.minX / density) * density;
  const stop = (Math.floor(staff.maxX / density) + 1) * density;
  const grid: StaffPoint[] = [];
  let x = start;
  anchors.forEach((anchor, i) => {
    const toLeft = np.range(toDensity(x), toDensity(anchor.symbol.center[0]), density);
    let toRight: number[], rightStop: number;
    if (i < anchors.length - 1) {
      const a = Math.trunc(anchor.symbol.center[0]);
      rightStop = Math.trunc((anchor.symbol.center[0] + anchors[i + 1].symbol.center[0]) / 2);
      toRight = np.range(a, rightStop, density);
    } else {
      rightStop = toDensity(stop);
      toRight = np.range(toDensity(anchor.symbol.center[0]), rightStop, density);
    }
    x = rightStop;
    grid.push(...[...resampleStaffSegment(anchor, staff, toLeft.slice().reverse())].reverse());
    grid.push(...resampleStaffSegment(anchor, staff, toRight));
  });
  return new Staff(grid);
}

function filterEdgeOfVision(staffs: Staff[], h: number, w: number): Staff[] {
  const usual = np.mean(staffs.map((s) => s.maxX - s.minX));
  return staffs.filter((s) => {
    if (s.maxY >= h || s.minY < 0) return false;
    const shorter = s.maxX - s.minX < usual / 2;
    const beyond = s.minX < 0.01 * w || s.maxX > 0.99 * w;
    return !(beyond && shorter);
  });
}

function mainColumn(extents: [number, number][]): [number, number] {
  const longest = Math.max(...extents.map(([l, r]) => r - l));
  const long = extents.filter(([l, r]) => r - l >= 0.75 * longest);
  return [np.median(long.map((e) => e[0])), np.median(long.map((e) => e[1]))];
}

function shareInColumn(left: number, right: number, column: [number, number]): number {
  const inside = Math.min(right, column[1]) - Math.max(left, column[0]);
  return right > left ? inside / (right - left) : 0;
}

function leftPage(staffs: Staff[]): Staff[] {
  const unit = np.median(staffs.map((s) => s.averageUnitSize));
  for (const split of [...new Set(staffs.map((s) => s.maxX))].sort((a, b) => a - b)) {
    const left = staffs.filter((s) => s.maxX <= split), right = staffs.filter((s) => s.maxX > split);
    if (left.length < 2 || right.length < 2) continue;
    if (Math.min(...right.map((s) => s.minX)) - split < 2 * unit) continue;
    const lw = np.median(left.map((s) => s.maxX - s.minX)), rw = np.median(right.map((s) => s.maxX - s.minX));
    if (lw >= rw / 2) return left;
  }
  return staffs;
}

function filterNeighborPage(staffs: Staff[]): Staff[] {
  if (!staffs.length) return staffs;
  staffs = leftPage(staffs);
  const column = mainColumn(staffs.map((s) => [s.minX, s.maxX]));
  const minWidth = (column[1] - column[0]) / 2;
  return staffs.filter((s) => s.maxX - s.minX >= minWidth || shareInColumn(s.minX, s.maxX, column) >= 0.5);
}

function filterUnusualAnchors(anchors: StaffAnchor[]): StaffAnchor[] {
  if (!anchors.length) return anchors;
  const u = anchors.map((a) => a.averageUnitSize);
  const avg = np.mean(u), dev = np.std(u);
  return anchors.filter((a) => !(Math.abs(a.averageUnitSize - avg) > 3 * dev));
}

function initZone(clefAnchors: StaffAnchor[], w: number): Range[] {
  const make = (a: number, b: number): Range => ({ start: Math.max(Math.trunc(a), 0), stop: Math.min(Math.trunc(b), w) });
  const ranges = clefAnchors.map((c) => make(c.symbol.bottomLeft[0], c.symbol.topRight[0] + 10)).sort((a, b) => a.start - b.start);
  const result: Range[] = [];
  ranges.forEach((r, i) => {
    if (i === 0) result.push(r);
    else if (r.start < result[result.length - 1].stop) result[result.length - 1] = { start: result[result.length - 1].start, stop: r.stop };
    else result.push(r);
  });
  return result;
}

/** The group number of every peak (filter_line_peaks; its list of valid peaks isn't used by homr). */
function lineGroups(peaks: number[], maxGapRatio = 1.5): number[] {
  const gaps = np.diff(peaks).sort((a, b) => a - b);
  const count = Math.max(5, pyRound(peaks.length * 0.2));
  const approxUnit = np.mean(gaps.slice(0, count));
  const maxGap = approxUnit * maxGapRatio;
  const ext = [peaks[0] - maxGap - 1, ...peaks];
  const groups: number[] = [];
  let group = -1;
  for (let i = 1; i < ext.length; i++) {
    if (ext[i] - ext[i - 1] > maxGap) group++;
    groups.push(group);
  }
  return groups;
}

function findHorizontalLines(img: Image, zone: Range, unitSize: number): number[][] {
  const counts = [0];
  for (let y = 0; y < img.h; y++) {
    let c = 0;
    for (let x = zone.start; x < Math.min(zone.stop, img.w); x++) if (img.data[y * img.w + x] > 0) c++;
    counts.push(c & 0xffff);
  }
  counts.push(0);
  const sd = np.std(counts);
  if (sd === 0) return [];
  const m = np.mean(counts);
  const norm = counts.map((c) => (c - m) / sd);
  const centers = findPeaks(norm, 0, 0.7 * unitSize, 1).map((c) => c - 1);
  if (centers.length < constants.numberOfLinesOnAStaff) return [];
  const groups = lineGroups(centers);
  const grouped = new Map<number, number[]>();
  centers.forEach((c, i) => { if (!grouped.has(groups[i])) grouped.set(groups[i], []); grouped.get(groups[i])!.push(c); });
  return [...grouped.values()].filter((g) => g.length === constants.numberOfLinesOnAStaff).map((g) => g.slice().sort((a, b) => a - b));
}

function findFiveLineGroups(img: Image, zones: Range[], unitSize: number): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = [];
  for (const zone of zones) {
    for (const group of findHorizontalLines(img, zone, unitSize)) {
      const minY = Math.min(...group), maxY = Math.max(...group);
      const cy = (minY + maxY) / 2, cx = zone.start + (zone.stop - zone.start) / 2;
      result.push(new RotatedBoundingBox([[Math.trunc(cx), Math.trunc(cy)], [zone.stop - zone.start, Math.trunc(maxY - minY)], 0], new Int32Array(0), 0));
    }
  }
  return result;
}

function predictOtherAnchorsFromClefs(clefAnchors: StaffAnchor[], img: Image): RotatedBoundingBox[] {
  if (!clefAnchors.length) return [];
  const unit = np.mean(clefAnchors.map((a) => a.averageUnitSize));
  const symbols = clefAnchors.map((a) => a.symbol);
  return findFiveLineGroups(img, initZone(clefAnchors, img.w), unit).filter((r) => !r.isOverlappingWithAny(symbols));
}

const slicesAcrossPage = [0.2, 0.35, 0.5, 0.65, 0.8];

function findStaffsWithoutClef(raw: RawStaff[], clefAnchors: StaffAnchor[], fragments: RotatedBoundingBox[], img: Image): RawStaff[] {
  if (!raw.length || !clefAnchors.length) return [];
  const unit = np.mean(clefAnchors.map((a) => a.averageUnitSize));
  const w = img.w;
  const sw = Math.max(10, Math.trunc(2 * unit));
  const zones = slicesAcrossPage.map((f) => ({ start: Math.trunc(f * w), stop: Math.min(w, Math.trunc(f * w) + sw) }));
  const boxes = findFiveLineGroups(img, zones, unit).filter((b) => !b.isOverlappingWithAny(raw));
  const anchors = filterUnusualAnchors(findStaffAnchors(fragments, boxes, true));
  const candidates = removeDuplicateStaffs(findRawStaffsByConnectingLineFragments(anchors, fragments));
  const column = mainColumn(raw.map((s) => [s.minX, s.maxX]));
  const minWidth = (column[1] - column[0]) / 2;
  return candidates.filter((c) => c.maxX - c.minX >= minWidth && shareInColumn(c.minX, c.maxX, column) >= 0.9 && !raw.some((s) => c.isOverlapping(s)));
}

/** Splits wide fragments into parts of at most limit pixels, which follow a curved line better. */
export function breakWideFragments(fragments: RotatedBoundingBox[], limit = 100): RotatedBoundingBox[] {
  const result: RotatedBoundingBox[] = [];
  for (const fragment of fragments) {
    let rest = fragment;
    while (rest.size[0] > limit) {
      const pts: [number, number][] = [];
      for (let i = 0; i < rest.contours.length; i += 2) pts.push([rest.contours[i], rest.contours[i + 1]]);
      const minX = Math.min(...pts.map((p) => p[0]));
      const left = pts.filter((p) => p[0] < minX + limit).sort((a, b) => a[0] - b[0]);
      const right = pts.filter((p) => p[0] >= minX + limit).sort((a, b) => a[0] - b[0]);
      if (!left.length || !right.length) break;
      left.push(right[0]);
      right.push(left[left.length - 1]);
      result.push(createRotatedBoundingBox(Int32Array.from(left.flat()), rest.debugId));
      rest = createRotatedBoundingBox(Int32Array.from(right.flat()), rest.debugId);
    }
    result.push(rest);
  }
  return result;
}

/** The unit size from the staff lines around clefs, for pages without noteheads. */
export function estimateUnitSizeFromClefs(fragments: RotatedBoundingBox[], clefsKeys: RotatedBoundingBox[]): number | null {
  const anchors = findStaffAnchors(fragments, clefsKeys, true);
  if (!anchors.length) return null;
  return np.median(anchors.map((a) => a.averageUnitSize));
}

/** Finds the staffs of the page. Staffs can be warped, have gaps and can be interrupted by symbols. */
export function detectStaff(image: Image, fragments: RotatedBoundingBox[], clefsKeys: RotatedBoundingBox[], likelyBarOrRestsLines: RotatedBoundingBox[], symbols?: Image): Staff[] {
  const clefAnchors = findStaffAnchors(fragments, clefsKeys, true);
  let anchors = [...clefAnchors];
  const otherClefs = predictOtherAnchorsFromClefs(clefAnchors, image);
  anchors.push(...findStaffAnchors(fragments, otherClefs, true));
  anchors.push(...findStaffAnchors(fragments, likelyBarOrRestsLines, false));
  anchors = filterUnusualAnchors(anchors);
  const withDuplicates = findRawStaffsByConnectingLineFragments(anchors, fragments);
  let raw = removeDuplicateStaffs(withDuplicates);
  let ink = image;
  if (symbols) {
    ink = { w: image.w, h: image.h, c: 1, data: new Uint8Array(image.data.length) };
    for (let i = 0; i < ink.data.length; i++) ink.data[i] = image.data[i] > 0 || symbols.data[i] > 0 ? 1 : 0;
  }
  raw = mergeStaffsInSameRow(raw, ink);
  raw.push(...findStaffsWithoutClef(raw, clefAnchors, fragments, image));
  let staffs = raw.map(resampleStaff);
  staffs = filterEdgeOfVision(staffs, image.h, image.w);
  staffs = filterNeighborPage(staffs);
  return staffs.sort((a, b) => a.minY - b.minY);
}
