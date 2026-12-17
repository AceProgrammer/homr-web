// Port of homr/note_detection.py and add_bar_lines_to_staffs from homr/bar_line_detection.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type AngledBoundingBox, BoundingEllipse, type RotatedBoundingBox, boxPoints } from './boxes';
import * as constants from './constants';
import { type Image, pyRound } from './image';
import { BarLine, Note, type Staff, StemDirection } from './model';

type Rect = [number, number, number, number];

export class NoteheadWithStem {
  constructor(public notehead: BoundingEllipse, public stem: RotatedBoundingBox | null, public stemDirection: StemDirection | null = null) {}
}

/** Python slice bounds of a sequence of length n. */
function pySlice(start: number, stop: number, n: number): [number, number] {
  const norm = (v: number): number => (v < 0 ? Math.max(v + n, 0) : Math.min(v, n));
  return [norm(start), norm(stop)];
}

function adjustBbox(b: Rect, noteheads: Image): Rect {
  const [y0, y1] = pySlice(b[1], b[3], noteheads.h);
  const [x0, x1] = pySlice(b[0], b[2], noteheads.w);
  let min = Infinity, max = -Infinity;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      if (noteheads.data[y * noteheads.w + x] > 0) { if (y - y0 < min) min = y - y0; if (y - y0 > max) max = y - y0; }
    }
  }
  if (min === Infinity) return b;
  return [b[0], min + b[1] - 1, b[2], max + b[1] + 1];
}

function getCenter(b: Rect): [number, number] {
  return [Math.trunc(pyRound((b[0] + b[2]) / 2)), Math.trunc(pyRound((b[1] + b[3]) / 2))];
}

function checkBboxSize(b: Rect, noteheads: Image, unitSize: number): Rect[] {
  const w = b[2] - b[0], h = b[3] - b[1];
  const [cx] = getCenter(b);
  const noteW = constants.NOTEHEAD_SIZE_RATIO * unitSize, noteH = unitSize;
  let result: Rect[] = [];
  if (Math.abs(w - noteW) > Math.abs(w - noteW * 2)) {
    const left = adjustBbox([b[0], b[1], cx, b[3]], noteheads);
    const right = adjustBbox([cx, b[1], b[2], b[3]], noteheads);
    result.push(...checkBboxSize(left, noteheads, unitSize), ...checkBboxSize(right, noteheads, unitSize));
  }
  if (result.length) {
    result = result.flatMap((r) => checkBboxSize(r, noteheads, unitSize));
  } else {
    const n = Math.trunc(pyRound(h / noteH));
    if (n > 0) {
      const subH = Math.floor(h / n);
      for (let i = 0; i < n; i++) result.push([b[0], pyRound(b[1] + i * subH), b[2], pyRound(b[1] + (i + 1) * subH)]);
    }
  }
  return result;
}

function splitClumpsOfNoteheads(nh: NoteheadWithStem, noteheads: Image, staff: Staff): NoteheadWithStem[] {
  const e = nh.notehead;
  const b: Rect = [Math.trunc(e.topLeft[0]), Math.trunc(e.topLeft[1]), Math.trunc(e.bottomRight[0]), Math.trunc(e.bottomRight[1])];
  const boxes = checkBboxSize(b, noteheads, staff.averageUnitSize);
  if (boxes.length <= 1) return [nh];
  return boxes.map((r) => new NoteheadWithStem(new BoundingEllipse([getCenter(r), [r[2] - r[0], r[3] - r[1]], 0], e.contours, e.debugId), nh.stem, nh.stemDirection));
}

/** TouchFilter of homr: a quick check before the exact one, with +1 as margin for rounding. */
function mightTouch(a: AngledBoundingBox, b: AngledBoundingBox): boolean {
  const d = Math.hypot(a.box[0][0] - b.box[0][0], a.box[0][1] - b.box[0][1]);
  return d <= Math.max(...a.box[1]) + Math.max(...b.box[1]) + 1;
}

/** Combines noteheads with their stems, which tells which vertical lines are stems and which are bar lines. */
export function combineNoteheadsWithStems(noteheads: BoundingEllipse[], stems: RotatedBoundingBox[]): NoteheadWithStem[] {
  const sorted = noteheads.slice().sort((a, b) => a.box[0][1] - b.box[0][1]);
  return sorted.map((nh) => {
    const thick = nh.makeBoxThicker(15);
    for (const stem of stems) {
      if (mightTouch(stem, thick) && stem.isOverlapping(thick)) {
        return new NoteheadWithStem(nh, stem, stem.center[1] < nh.center[1] ? StemDirection.UP : StemDirection.DOWN);
      }
    }
    return new NoteheadWithStem(nh, null, null);
  });
}

export function addNotesToStaffs(staffs: Staff[], noteheads: NoteheadWithStem[], noteheadPred: Image): Note[] {
  const result: Note[] = [];
  for (const staff of staffs) {
    for (const chunk of noteheads) {
      if (!staff.isOnStaffZone(chunk.notehead)) continue;
      const center = chunk.notehead.center;
      const p0 = staff.getAt(center[0]);
      if (!p0) continue;
      if (chunk.notehead.size[0] < 0.5 * p0.averageUnitSize || chunk.notehead.size[1] < 0.5 * p0.averageUnitSize) continue;
      for (const nh of splitClumpsOfNoteheads(chunk, noteheadPred, staff)) {
        const p = staff.getAt(center[0]);
        if (!p) continue;
        const [w, h] = nh.notehead.size, u = p.averageUnitSize;
        if (w < 0.5 * u || w > 3 * u || h < 0.5 * u || h > 2 * u) continue;
        const note = new Note(nh.notehead, p.findPositionInUnitSizes(nh.notehead), nh.stem, nh.stemDirection);
        result.push(note);
        staff.addSymbol(note);
      }
    }
  }
  return result;
}

/** Adds the bar lines which reach from the top to the bottom line of a staff, centered on its middle line. */
export function addBarLinesToStaffs(staffs: Staff[], barLines: RotatedBoundingBox[]): void {
  const f = Math.fround;
  for (const bar of barLines) {
    const c = boxPoints(bar.box);
    const x = f(f(f(f(c[0] + c[2]) + c[4]) + c[6]) / 4);
    const top = Math.min(c[1], c[3], c[5], c[7]), bottom = Math.max(c[1], c[3], c[5], c[7]);
    for (const staff of staffs) {
      const p = staff.getAt(x);
      if (!p) continue;
      const unit = (p.y[p.y.length - 1] - p.y[0]) / (p.y.length - 1);
      if (top <= p.y[0] + 0.5 * unit && bottom >= p.y[p.y.length - 1] - 0.5 * unit) {
        staff.addSymbol(new BarLine(bar, [x, (p.y[0] + p.y[p.y.length - 1]) / 2]));
      }
    }
  }
}
