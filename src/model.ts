// Port of homr/model.py: the symbols on a staff, the staff grid and grand staffs.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type AngledBoundingBox, type BoundingBox, type BoundingEllipse, type RotatedBoundingBox } from './boxes';
import * as constants from './constants';
import { pyRound } from './image';
import * as np from './np';

export type Pt = [number, number];
export type Transformation = (p: Pt) => Pt;

export abstract class SymbolOnStaff {
  constructor(public center: Pt) {}
  abstract copy(): SymbolOnStaff;
  transformCoordinates(t: Transformation): this {
    const c = this.copy() as this;
    c.center = t(this.center);
    return c;
  }
}

export class Accidental extends SymbolOnStaff {
  constructor(public box: BoundingBox, public position: number) { super(box.center); }
  copy(): Accidental { return new Accidental(this.box, this.position); }
}

export class Rest extends SymbolOnStaff {
  hasDot = false;
  constructor(public box: BoundingBox) { super(box.center); }
  copy(): Rest { return new Rest(this.box); }
}

export enum StemDirection { UP = 1, DOWN = 2 }

export class Note extends SymbolOnStaff {
  hasDot = false;
  beams: RotatedBoundingBox[] = [];
  flags: RotatedBoundingBox[] = [];
  constructor(public box: BoundingEllipse, public position: number, public stem: RotatedBoundingBox | null, public stemDirection: StemDirection | null) {
    super(box.center);
  }
  copy(): Note { return new Note(this.box, this.position, this.stem, this.stemDirection); }
}

export class BarLine extends SymbolOnStaff {
  constructor(public box: RotatedBoundingBox, center?: Pt) { super(center ?? box.center); }
  copy(): BarLine { return new BarLine(this.box, this.center); }
}

export class Clef extends SymbolOnStaff {
  constructor(public box: BoundingBox) { super(box.center); }
  copy(): Clef { return new Clef(this.box); }
}

export class StaffPoint {
  averageUnitSize: number;
  constructor(public x: number, public y: number[], public angle: number) {
    if (y.length % constants.numberOfLinesOnAStaff !== 0) throw new Error('A staff must consist of 5, 10, ... lines');
    this.averageUnitSize = np.mean(np.diff(y));
  }

  merge(other: StaffPoint): StaffPoint {
    if (Math.abs(this.x - other.x) > 1e-3) throw new Error("Can't merge points at different positions");
    const y = [...this.y, ...other.y].sort((a, b) => a - b);
    return new StaffPoint(this.x, y, (this.angle + other.angle) / 2);
  }

  findPositionInUnitSizes(box: AngledBoundingBox): number {
    const c = box.center;
    const idx = np.argmin(this.y.map((v) => Math.abs(v - c[1])));
    const distance = this.y[idx] - c[1];
    const inUnits = pyRound((2 * distance) / this.averageUnitSize);
    return 2 * (this.y.length - idx) + inUnits - 1;
  }

  transformCoordinates(t: Transformation): StaffPoint {
    const xy = this.y.map((v) => t([this.x, v]));
    return new StaffPoint(np.mean(xy.map((p) => p[0])), xy.map((p) => p[1]), this.angle);
  }
}

export class Staff {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  averageUnitSize: number;
  symbols: SymbolOnStaff[] = [];
  isGrandstaff = false;
  private yTolerance: number;

  constructor(public grid: StaffPoint[]) {
    this.minX = grid[0].x;
    this.maxX = grid[grid.length - 1].x;
    this.minY = Math.min(...grid.map((p) => Math.min(...p.y)));
    this.maxY = Math.max(...grid.map((p) => Math.max(...p.y)));
    this.averageUnitSize = np.median(grid.map((p) => p.averageUnitSize));
    this.yTolerance = constants.maxNumberOfLedgerLines * this.averageUnitSize;
  }

  isOnStaffZone(item: AngledBoundingBox): boolean {
    const p = this.getAt(item.center[0]);
    if (!p) return false;
    return !(item.center[1] > p.y[p.y.length - 1] + this.yTolerance || item.center[1] < p.y[0] - this.yTolerance);
  }

  merge(other: Staff): Staff {
    const a = new Map<number, StaffPoint>(), b = new Map<number, StaffPoint>();
    for (const p of this.grid) a.set(Math.trunc(pyRound(p.x)), p);
    for (const p of other.grid) b.set(Math.trunc(pyRound(p.x)), p);
    const xs = [...a.keys()].filter((x) => b.has(x)).sort((m, n) => m - n);
    const result = new Staff(xs.map((x) => a.get(x)!.merge(b.get(x)!)));
    result.symbols.push(...this.symbols, ...other.symbols);
    result.isGrandstaff = true;
    return result;
  }

  /** Inverse of merge: splits a grand staff into its upper and lower staff. */
  split(): [Staff, Staff] | null {
    const lines = constants.numberOfLinesOnAStaff;
    const grid = this.grid.filter((p) => p.y.length === 2 * lines);
    if (!grid.length) return null;
    const upper = new Staff(grid.map((p) => new StaffPoint(p.x, p.y.slice(0, lines), p.angle)));
    const lower = new Staff(grid.map((p) => new StaffPoint(p.x, p.y.slice(lines), p.angle)));
    const boundary = np.median(grid.map((p) => (p.y[lines - 1] + p.y[lines]) / 2));
    for (const s of this.symbols) (s.center[1] < boundary ? upper : lower).addSymbol(s);
    return [upper, lower];
  }

  addSymbol(s: SymbolOnStaff): void { this.symbols.push(s); }

  getAt(x: number): StaffPoint | null {
    let best = this.grid[0];
    for (const p of this.grid) if (Math.abs(p.x - x) < Math.abs(best.x - x)) best = p;
    if (Math.abs(best.x - x) > constants.staffPositionTolerance) return null;
    return best;
  }

  getNotes(): Note[] { return this.symbols.filter((s): s is Note => s instanceof Note); }

  extendToXRange(minX: number, maxX: number): Staff {
    const grid = this.grid.slice();
    if (minX >= 0 && minX < grid[0].x) grid.unshift(new StaffPoint(minX, grid[0].y, grid[0].angle));
    if (maxX >= 0 && maxX > grid[grid.length - 1].x) grid.push(new StaffPoint(maxX, grid[grid.length - 1].y, grid[grid.length - 1].angle));
    return new Staff(grid);
  }

  copy(): Staff { return new Staff(this.grid); }

  transformCoordinates(t: Transformation): Staff {
    const c = new Staff(this.grid.map((p) => p.transformCoordinates(t)));
    c.symbols = this.symbols.map((s) => s.transformCoordinates(t));
    c.isGrandstaff = this.isGrandstaff;
    return c;
  }
}

/** A grand staff or a staff with multiple voices. */
export class MultiStaff {
  staffs: Staff[];
  constructor(staffs: Staff[], public connections: RotatedBoundingBox[], public certain = false) {
    this.staffs = staffs.slice().sort((a, b) => a.minY - b.minY);
  }

  merge(other: MultiStaff): MultiStaff {
    const staffs: Staff[] = [], conns: RotatedBoundingBox[] = [];
    for (const s of [...this.staffs, ...other.staffs]) if (!staffs.includes(s)) staffs.push(s);
    for (const c of [...this.connections, ...other.connections]) if (!conns.some((k) => k.equals(c))) conns.push(c);
    return new MultiStaff(staffs, conns);
  }

  breakApart(): MultiStaff[] { return this.staffs.map((s) => new MultiStaff([s], [])); }
}
