// Port of homr/bounding_boxes.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import * as constants from './constants';
import { type Image, getCv, toMat } from './image';

/** OpenCV's RotatedRect as homr keeps it: ((cx, cy), (w, h), angle). */
export type RotRect = [[number, number], [number, number], number];
/** Points as x, y pairs (a contour or a polygon). */
export type Poly = Int32Array;

const f = Math.fround;

/** cv2.boxPoints, in float32 as OpenCV computes it. */
export function boxPoints(box: RotRect): Float32Array {
  const cx = f(box[0][0]), cy = f(box[0][1]), w = f(box[1][0]), h = f(box[1][1]);
  const ang = (f(box[2]) * Math.PI) / 180;
  const b = f(f(Math.cos(ang)) * 0.5), a = f(f(Math.sin(ang)) * 0.5);
  const p = new Float32Array(8);
  p[0] = f(f(cx - f(a * h)) - f(b * w));
  p[1] = f(f(cy + f(b * h)) - f(a * w));
  p[2] = f(f(cx + f(a * h)) - f(b * w));
  p[3] = f(f(cy - f(b * h)) - f(a * w));
  p[4] = f(f(cx + f(a * h)) + f(b * w));
  p[5] = f(f(cy - f(b * h)) + f(a * w));
  p[6] = f(f(cx - f(a * h)) + f(b * w));
  p[7] = f(f(cy + f(b * h)) + f(a * w));
  return p;
}

/** boxPoints(box).astype(np.int64) */
export function boxPolygon(box: RotRect): Poly {
  return Int32Array.from(boxPoints(box), (v) => Math.trunc(v));
}

function polyMat(p: ArrayLike<number>, float = false) {
  const cv = getCv();
  return cv.matFromArray(p.length / 2, 1, float ? cv.CV_32FC2 : cv.CV_32SC2, Array.from(p));
}

/** cv2.pointPolygonTest(poly, pt, False): 1 inside, 0 on the edge, -1 outside. */
export function pointPolygonTest(poly: Poly, x: number, y: number): number {
  const cv = getCv();
  const m = polyMat(poly);
  const r = cv.pointPolygonTest(m, new cv.Point(x, y), false);
  m.delete();
  return r;
}

export function doPolygonsOverlap(p1: Poly, p2: Poly): boolean {
  const cv = getCv();
  const a = polyMat(p1, true), b = polyMat(p2, true), out = new cv.Mat();
  const area = cv.intersectConvexConvex(a, b, out, true);
  a.delete(); b.delete(); out.delete();
  if (area > 0) return true;
  for (let i = 0; i < p1.length; i += 2) if (pointPolygonTest(p2, p1[i], p1[i + 1]) >= 0) return true;
  for (let i = 0; i < p2.length; i += 2) if (pointPolygonTest(p1, p2[i], p2[i + 1]) >= 0) return true;
  return false;
}

export abstract class AnyPolygon {
  constructor(public polygon: Poly) {}
}

/** An axis aligned box (x1, y1, x2, y2). */
export class BoundingBox extends AnyPolygon {
  center: [number, number];
  size: [number, number];
  rotatedBox: RotRect;
  constructor(public box: [number, number, number, number], public contours: Poly, public debugId = 0) {
    const center: [number, number] = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
    const size: [number, number] = [box[2] - box[0], box[3] - box[1]];
    const rotated: RotRect = [center, size, 0];
    super(boxPolygon(rotated));
    this.center = center;
    this.size = size;
    this.rotatedBox = rotated;
  }

  increaseSizeInEachDimension(increase: number, imageW: number, imageH: number): BoundingBox {
    return new BoundingBox(
      [Math.max(this.box[0] - increase, 0), Math.max(this.box[1] - increase, 0), Math.min(this.box[2] + increase, imageW), Math.min(this.box[3] + increase, imageH)],
      this.contours,
      this.debugId,
    );
  }
}

function normalizeBox(box: RotRect): RotRect {
  let angle = box[2];
  const [c, s] = box;
  if (angle > 135) return [[c[0], c[1]], [s[0], s[1]], angle - 180];
  if (angle < -135) return [[c[0], c[1]], [s[0], s[1]], angle + 180];
  if (angle > 45) { angle -= 90; return [[c[0], c[1]], [s[1], s[0]], angle]; }
  if (angle < -45) { angle += 90; return [[c[0], c[1]], [s[1], s[0]], angle]; }
  return [[c[0], c[1]], [s[0], s[1]], angle];
}

export abstract class AngledBoundingBox extends AnyPolygon {
  box: RotRect;
  center: [number, number];
  size: [number, number];
  angle: number;
  topLeft: [number, number];
  bottomLeft: [number, number];
  topRight: [number, number];
  bottomRight: [number, number];
  readonly key: string;

  constructor(box: RotRect, public contours: Poly, polygon: Poly, public debugId = 0) {
    super(polygon);
    this.box = normalizeBox(box);
    this.center = this.box[0];
    this.size = this.box[1];
    this.angle = this.box[2];
    const hw = this.box[1][0] / 2, hh = this.box[1][1] / 2, [cx, cy] = this.center;
    this.topLeft = [cx - hw, cy - hh];
    this.bottomLeft = [cx - hw, cy + hh];
    this.topRight = [cx + hw, cy - hh];
    this.bottomRight = [cx + hw, cy + hh];
    this.key = `${this.box[0][0]},${this.box[0][1]},${this.box[1][0]},${this.box[1][1]},${this.box[2]}`;
  }

  isOverlapping(other: AnyPolygon): boolean {
    if (!this.canShapesPossiblyTouch(other)) return false;
    return doPolygonsOverlap(this.polygon, other.polygon);
  }

  isOverlappingWithAny(others: AngledBoundingBox[]): boolean {
    for (const o of others) if (this.isOverlapping(o)) return true;
    return false;
  }

  protected canShapesPossiblyTouch(other: AnyPolygon): boolean {
    const [c1, a1] = this.box;
    let c2: [number, number], a2: [number, number];
    if (other instanceof BoundingBox) [c2, a2] = other.rotatedBox;
    else if (other instanceof AngledBoundingBox) [c2, a2] = other.box;
    else throw new Error('Unknown type');
    const distance = ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5;
    return !(distance > Math.max(a1[0], a1[1]) + Math.max(a2[0], a2[1]));
  }

  equals(o: unknown): boolean {
    return o instanceof AngledBoundingBox && o.key === this.key;
  }
}

export class RotatedBoundingBox extends AngledBoundingBox {
  constructor(box: RotRect, contours: Poly, debugId = 0) {
    super(box, contours, boxPolygon(box), debugId);
  }

  isIntersecting(other: RotatedBoundingBox): boolean {
    if (!this.canShapesPossiblyTouch(other)) return false;
    const cv = getCv();
    const r1 = new cv.RotatedRect(new cv.Point(this.box[0][0], this.box[0][1]), new cv.Size(this.box[1][0], this.box[1][1]), this.box[2]);
    const r2 = new cv.RotatedRect(new cv.Point(other.box[0][0], other.box[0][1]), new cv.Size(other.box[1][0], other.box[1][1]), other.box[2]);
    const pts = new cv.Mat();
    const r = cv.rotatedRectangleIntersection(r1, r2, pts);
    pts.delete();
    return r !== cv.INTERSECT_NONE;
  }

  ensureMinDimension(minW: number, minH: number): RotatedBoundingBox {
    return new RotatedBoundingBox([[this.box[0][0], this.box[0][1]], [Math.max(this.box[1][0], minW), Math.max(this.box[1][1], minH)], this.box[2]], this.contours, this.debugId);
  }

  makeBoxThicker(t: number): RotatedBoundingBox {
    if (t <= 0) return this;
    return new RotatedBoundingBox([[this.box[0][0], this.box[0][1]], [this.box[1][0] + t, this.box[1][1] + t], this.box[2]], this.contours, this.debugId);
  }

  moveToXHorizontalBy(dx: number): RotatedBoundingBox {
    return new RotatedBoundingBox([[this.center[0] + dx, this.center[1]], this.box[1], this.box[2]], this.contours, this.debugId);
  }

  makeBoxTaller(t: number): RotatedBoundingBox {
    return new RotatedBoundingBox([[this.box[0][0], this.box[0][1]], [this.box[1][0], this.box[1][1] + t], this.box[2]], this.contours, this.debugId);
  }

  makeBoxTallerKeepCenter(t: number): RotatedBoundingBox {
    return new RotatedBoundingBox([[this.box[0][0], this.box[0][1] - Math.floor(t / 2)], [this.box[1][0], this.box[1][1] + t], this.box[2]], this.contours, this.debugId);
  }

  getCenterExtrapolated(x: number): number {
    return (x - this.box[0][0]) * Math.tan((this.box[2] / 180) * Math.PI) + this.box[0][1];
  }

  isOverlappingExtrapolated(other: RotatedBoundingBox, unitSize: number): boolean {
    const [left, right] = this.box[0][0] > other.box[0][0] ? [other, this] : [this, other];
    const centerX = (left.center[0] + right.center[0]) * 0.5;
    const tolerance = constants.toleranceForStaffLineDetection(unitSize);
    const maxGap = constants.maxLineGapSize(unitSize);
    if (centerX - left.center[0] - Math.floor(left.size[0] / 2) > maxGap || right.center[0] - centerX - Math.floor(right.size[0] / 2) > maxGap) return false;
    const la = Math.tan((left.box[2] * Math.PI) / 180), ra = Math.tan((right.box[2] * Math.PI) / 180);
    const ly = (centerX - left.box[0][0]) * la + left.box[0][1];
    const ry = (centerX - right.box[0][0]) * ra + right.box[0][1];
    return Math.abs(ly - ry) <= tolerance;
  }
}

/** cv2.ellipse2Poly with integer arguments, as homr calls it. */
export function ellipsePolygon(box: RotRect): Poly {
  const cv = getCv();
  const pts = new cv.PointVector();
  cv.ellipse2Poly(new cv.Point(Math.trunc(box[0][0]), Math.trunc(box[0][1])), new cv.Size(Math.trunc(box[1][0] / 2), Math.trunc(box[1][1] / 2)), Math.trunc(box[2]), 0, 360, 1, pts);
  const out = new Int32Array(pts.size() * 2);
  for (let i = 0; i < pts.size(); i++) { const p = pts.get(i); out[i * 2] = p.x; out[i * 2 + 1] = p.y; }
  pts.delete();
  return out;
}

export class BoundingEllipse extends AngledBoundingBox {
  constructor(box: RotRect, contours: Poly, debugId = 0) {
    super(box, contours, ellipsePolygon(box), debugId);
  }

  makeBoxThicker(t: number): BoundingEllipse {
    return new BoundingEllipse([[this.box[0][0], this.box[0][1]], [this.box[1][0] + t, this.box[1][1] + t], this.box[2]], this.contours, this.debugId);
  }

  makeBoxTaller(t: number): RotatedBoundingBox {
    return new RotatedBoundingBox([[this.box[0][0], this.box[0][1]], [this.box[1][0], this.box[1][1] + t], this.box[2]], this.contours, this.debugId);
  }
}

function hasBoxValidSize(b: RotRect): boolean {
  return !Number.isNaN(b[1][0]) && !Number.isNaN(b[1][1]) && b[1][0] > 0 && b[1][1] > 0;
}

function rectOf(r: { center: { x: number; y: number }; size: { width: number; height: number }; angle: number }): RotRect {
  return [[r.center.x, r.center.y], [r.size.width, r.size.height], r.angle];
}

export function minAreaRect(points: Poly): RotRect {
  const cv = getCv();
  const m = polyMat(points);
  const r = rectOf(cv.minAreaRect(m));
  m.delete();
  return r;
}

/** cv2.findContours(img, RETR_TREE, CHAIN_APPROX_SIMPLE) as a list of point lists. */
export function findContours(img: Image, mode?: number): Poly[] {
  const cv = getCv();
  const m = toMat(cv, img), cs = new cv.MatVector(), h = new cv.Mat();
  cv.findContours(m, cs, h, mode ?? cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);
  const out: Poly[] = [];
  for (let i = 0; i < cs.size(); i++) { const c = cs.get(i); out.push(new Int32Array(c.data32S)); c.delete(); }
  m.delete(); cs.delete(); h.delete();
  return out;
}

export function createRotatedBoundingBoxes(img: Image, opts: { skipMerging?: boolean; minSize?: [number, number]; maxSize?: [number, number]; thickenBoxes?: number } = {}): RotatedBoundingBox[] {
  let boxes: RotatedBoundingBox[] = [];
  findContours(img).forEach((c, i) => {
    const fit = minAreaRect(c);
    if (!hasBoxValidSize(fit)) return;
    const box = new RotatedBoundingBox(fit, c, i);
    const { minSize, maxSize } = opts;
    if (minSize && (box.size[0] < minSize[0] || box.size[1] < minSize[1])) return;
    if (maxSize) {
      if (maxSize[0] > 0 && box.size[0] > maxSize[0]) return;
      if (maxSize[1] > 0 && box.size[1] > maxSize[1]) return;
    }
    boxes.push(box);
  });
  if (opts.skipMerging) return boxes;
  if (opts.thickenBoxes !== undefined) boxes = boxes.map((b) => b.makeBoxThicker(opts.thickenBoxes!));
  return boxForWholeGroup(mergeOverlayingBoundingBoxes(boxes));
}

export function createRotatedBoundingBox(contour: Poly, debugId: number): RotatedBoundingBox {
  return new RotatedBoundingBox(minAreaRect(contour), contour, debugId);
}

export function createBoundingEllipses(img: Image, opts: { skipMerging?: boolean; minSize?: [number, number]; maxSize?: [number, number] } = {}): BoundingEllipse[] {
  const cv = getCv();
  const boxes: BoundingEllipse[] = [];
  findContours(img).forEach((c, i) => {
    if (c.length / 2 < 5) return;
    const m = polyMat(c);
    const fit = rectOf(cv.fitEllipse(m));
    m.delete();
    if (!hasBoxValidSize(fit)) return;
    const box = new BoundingEllipse(fit, c, i);
    const { minSize, maxSize } = opts;
    if (minSize && (box.size[0] < minSize[0] || box.size[1] < minSize[1])) return;
    if (maxSize && (box.size[0] > maxSize[0] || box.size[1] > maxSize[1])) return;
    boxes.push(box);
  });
  if (opts.skipMerging) return boxes;
  return mergeOverlayingBoundingBoxes(boxes).map((g) => {
    const all = concatPolys(g.map((b) => b.contours));
    return new BoundingEllipse(minAreaRect(all), all);
  });
}

export function concatPolys(ps: Poly[]): Poly {
  const out = new Int32Array(ps.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of ps) { out.set(p, o); o += p.length; }
  return out;
}

function boxForWholeGroup(groups: AngledBoundingBox[][]): RotatedBoundingBox[] {
  return groups.map((g) => {
    const all = concatPolys(g.map((b) => b.contours));
    return new RotatedBoundingBox(minAreaRect(all), all);
  });
}

class UnionFind {
  parent: number[];
  rank: number[];
  constructor(n: number) { this.parent = Array.from({ length: n }, (_, i) => i); this.rank = new Array(n).fill(0); }
  find(x: number): number {
    while (this.parent[x] !== x) { this.parent[x] = this.parent[this.parent[x]]; x = this.parent[x]; }
    return x;
  }
  union(x: number, y: number): void {
    const rx = this.find(x), ry = this.find(y);
    if (rx === ry) return;
    if (this.rank[rx] > this.rank[ry]) this.parent[ry] = rx;
    else if (this.rank[rx] < this.rank[ry]) this.parent[rx] = ry;
    else { this.parent[ry] = rx; this.rank[rx]++; }
  }
}

export function mergeOverlayingBoundingBoxes<T extends AngledBoundingBox>(boxes: T[]): T[][] {
  const n = boxes.length;
  const uf = new UnionFind(n);
  const major = boxes.map((b) => Math.max(b.box[1][0], b.box[1][1]));
  for (let i = 0; i < n - 1; i++) {
    const [cx, cy] = boxes[i].box[0];
    for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(boxes[j].box[0][0] - cx, boxes[j].box[0][1] - cy);
      if (!(d <= major[j] + major[i] + 1)) continue;
      if (uf.find(i) !== uf.find(j) && boxes[i].isOverlapping(boxes[j])) uf.union(i, j);
    }
  }
  const groups = new Map<number, T[]>();
  for (let i = 0; i < n; i++) {
    const r = uf.find(i);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r)!.push(boxes[i]);
  }
  return [...groups.values()];
}
