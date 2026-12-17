// Port of homr/staff_dewarping.py: straightens a bent staff with a piecewise affine warp.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { warpAffineGray } from './warpAffine';
import { matVec23 } from './np';
import { type Image, f32, getCv, newImage } from './image';
import { type Staff } from './model';
import { Subdiv2D } from './subdiv2d';

type P = [number, number];
/** A 2x3 affine matrix in float64, row major. */
type Affine = number[];

/** cv2.boundingRect of points with whole number (or float32) coordinates. */
export function boundingRectOf(points: P[]): [number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of points) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const fx0 = Math.floor(x0), fy0 = Math.floor(y0);
  return [fx0, fy0, Math.floor(x1) - fx0 + 1, Math.floor(y1) - fy0 + 1];
}

/** mat @ [x, y, 1] with the point in float32, as numpy computes it. */
const apply = (m: Affine, x: number, y: number): P => matVec23(m, x, y);

/** cv2.invertAffineTransform for float64 matrices. */
export function invertAffine(m: Affine): Affine {
  let d = m[0] * m[4] - m[1] * m[3];
  d = d !== 0 ? 1 / d : 0;
  const a11 = m[4] * d, a22 = m[0] * d, a12 = -m[1] * d, a21 = -m[3] * d;
  return [a11, a12, -a11 * m[2] - a12 * m[5], a21, a22, -a21 * m[2] - a22 * m[5]];
}

/** cv2.getAffineTransform from three float32 points to three others (via opencv.js, same LU solve). */
function getAffineTransform(src: P[], dst: P[]): Affine {
  const cv = getCv();
  const s = cv.matFromArray(3, 1, cv.CV_32FC2, src.flat());
  const d = cv.matFromArray(3, 1, cv.CV_32FC2, dst.flat());
  try {
    const m = cv.getAffineTransform(s, d);
    const r = Array.from(m.data64F as Float64Array);
    m.delete();
    return r;
  } finally {
    s.delete(); d.delete();
  }
}

function isDegenerate(t: P[]): boolean {
  const v1x = f32(t[1][0] - t[0][0]), v1y = f32(t[1][1] - t[0][1]);
  const v2x = f32(t[2][0] - t[0][0]), v2y = f32(t[2][1] - t[0][1]);
  const area = f32(Math.abs(f32(f32(v1x * v2y) - f32(v1y * v2x))) / 2);
  return area < 1e-6;
}

/** Delaunay triangles of the points (indices into points), in Subdiv2D's order. */
export function delaunay(points: P[]): number[][] {
  if (points.length < 3) throw new Error('Need at least 3 points for triangulation');
  const [x, y, w, h] = boundingRectOf(points);
  const sub = new Subdiv2D(x - 10, y - 10, w + 20, h + 20);
  for (const p of points) sub.insert(p[0], p[1]);
  const findIndex = (px: number, py: number): number | null => {
    let best = -1, bestD = Infinity;
    points.forEach(([qx, qy], i) => {
      const dx = f32(qx - px), dy = f32(qy - py);
      const d = f32(Math.sqrt(f32(f32(dx * dx) + f32(dy * dy))));
      if (d < bestD) { bestD = d; best = i; }
    });
    return bestD < 1e-3 ? best : null;
  };
  const result: number[][] = [];
  for (const t of sub.getTriangleList()) {
    const i1 = findIndex(t[0], t[1]), i2 = findIndex(t[2], t[3]), i3 = findIndex(t[4], t[5]);
    if (i1 !== null && i2 !== null && i3 !== null) result.push([i1, i2, i3]);
  }
  return result;
}

const E10 = f32(1e-10);

function pointInTriangleF32(px: number, py: number, t: P[]): boolean {
  const x = f32(px), y = f32(py);
  const [[x0, y0], [x1, y1], [x2, y2]] = t;
  const denom = f32(f32(f32(y1 - y2) * f32(x0 - x2)) + f32(f32(x2 - x1) * f32(y0 - y2)));
  if (Math.abs(denom) < E10) return false;
  const a = f32(f32(f32(f32(y1 - y2) * f32(x - x2)) + f32(f32(x2 - x1) * f32(y - y2))) / denom);
  const b = f32(f32(f32(f32(y2 - y0) * f32(x - x2)) + f32(f32(x0 - x2) * f32(y - y2))) / denom);
  const c = f32(f32(1 - a) - b);
  return a >= -E10 && b >= -E10 && c >= -E10;
}

/** _is_point_in_triangle: the point meets numpy float32 corners, so it is rounded to float32 too. */
function isPointInTriangle(px: number, py: number, t: P[]): boolean {
  const x = f32(px), y = f32(py);
  const cross = (a: P, b: P) => f32(f32(f32(b[0] - a[0]) * f32(y - a[1])) - f32(f32(b[1] - a[1]) * f32(x - a[0])));
  const d1 = cross(t[0], t[1]), d2 = cross(t[1], t[2]), d3 = cross(t[2], t[0]);
  const neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
  return !(neg && pos);
}

export class PiecewiseAffineTransform {
  src: P[] = [];
  dst: P[] = [];
  simplices: number[][] = [];
  matrices: (Affine | null)[] = [];

  estimate(src: P[], dst: P[]): void {
    this.src = src.map(([x, y]) => [f32(x), f32(y)]);
    this.dst = dst.map(([x, y]) => [f32(x), f32(y)]);
    this.simplices = delaunay(this.src);
    this.matrices = this.simplices.map((s) => {
      const st = s.map((i) => this.src[i]), dt = s.map((i) => this.dst[i]);
      if (isDegenerate(st) || isDegenerate(dt)) return null;
      return getAffineTransform(st, dt);
    });
  }

  private findSimplex(x: number, y: number): number {
    for (let j = 0; j < this.simplices.length; j++) {
      if (pointInTriangleF32(x, y, this.simplices[j].map((i) => this.src[i]))) return j;
    }
    return -1;
  }

  transformPoint(p: P): P {
    const j = this.findSimplex(p[0], p[1]);
    if (j === -1 || j >= this.matrices.length) return p;
    const m = this.matrices[j];
    return m ? apply(m, p[0], p[1]) : p;
  }

  inverseTransformPoint(p: P): P {
    for (let j = 0; j < this.simplices.length; j++) {
      const m = this.matrices[j];
      if (!m || !isPointInTriangle(p[0], p[1], this.simplices[j].map((i) => this.dst[i]))) continue;
      return apply(invertAffine(m), p[0], p[1]);
    }
    return p;
  }

  /** warp_image for a gray image: every triangle warped on its own (linear), outside filled with fill. */
  warpImage(image: Image, fill = 1): Image {
    const cv = getCv();
    const W = image.w, H = image.h;
    const out = newImage(W, H, 1, fill);
    for (let k = 0; k < this.simplices.length; k++) {
      if (!this.matrices[k]) continue;
      const st = this.simplices[k].map((i) => this.src[i]), dt = this.simplices[k].map((i) => this.dst[i]);
      if (isDegenerate(st) || isDegenerate(dt)) continue;
      const sr = boundingRectOf(st), dr = boundingRectOf(dt);
      if (sr[2] <= 0 || sr[3] <= 0 || dr[2] <= 0 || dr[3] <= 0) continue;
      const sc: P[] = st.map(([x, y]) => [f32(x - sr[0]), f32(y - sr[1])]);
      const dc: P[] = dt.map(([x, y]) => [f32(x - dr[0]), f32(y - dr[1])]);
      if (isDegenerate(sc) || isDegenerate(dc)) continue;
      const m = getAffineTransform(sc, dc);
      // image[y:y+h, x:x+w] with numpy's clipping
      const clip = (v: number, n: number) => (v < 0 ? Math.max(0, n + v) : Math.min(v, n));
      const ys = clip(sr[1], H), ye = clip(sr[1] + sr[3], H), xs = clip(sr[0], W), xe = clip(sr[0] + sr[2], W);
      if (ye <= ys || xe <= xs) continue;
      const cw = xe - xs, ch = ye - ys, crop = new Uint8Array(cw * ch);
      for (let y = ys; y < ye; y++) crop.set(image.data.subarray(y * W + xs, y * W + xe), (y - ys) * cw);
      const wd = warpAffineGray(crop, cw, ch, m, dr[2], dr[3], fill);
      const mask = new cv.Mat(dr[3], dr[2], cv.CV_8UC1, new cv.Scalar(0));
      const pts = cv.matFromArray(3, 1, cv.CV_32SC2, dc.flatMap(([x, y]) => [Math.trunc(x), Math.trunc(y)]));
      cv.fillConvexPoly(mask, pts, new cv.Scalar(255));
      const y1 = dr[1], x1 = dr[0];
      const y1c = Math.max(0, y1), y2c = Math.min(H, y1 + dr[3]), x1c = Math.max(0, x1), x2c = Math.min(W, x1 + dr[2]);
      if (y2c > y1c && x2c > x1c) {
        const md = mask.data as Uint8Array;
        for (let y = y1c; y < y2c; y++) {
          for (let x = x1c; x < x2c; x++) {
            const i = (y - y1) * dr[2] + (x - x1);
            if (md[i] > 0) out.data[y * W + x] = wd[i];
          }
        }
      }
      mask.delete(); pts.delete();
    }
    return out;
  }
}

export class StaffDewarping {
  constructor(public tform: PiecewiseAffineTransform | null) {}
  dewarp(image: Image, fill = 1): Image { return this.tform ? this.tform.warpImage(image, fill) : image; }
  dewarpPoint(p: P): P { return this.tform ? this.tform.transformPoint(p) : p; }
  undewarpPoint(p: P): P { return this.tform ? this.tform.inverseTransformPoint(p) : p; }
}

function isPointOnImage(p: P, w: number, h: number): boolean {
  const m = 10;
  return !(p[0] < m || p[0] > w - m || p[1] < m || p[1] > h - m);
}

export function calculateSpanAndOptimalPoints(staff: Staff, w: number, h: number): [P[][], P[][]] {
  const span: P[][] = [], optimal: P[][] = [];
  let first: number | null = null;
  const step = Math.trunc(h / 6);
  if (step === 0) return [span, optimal];
  for (let y = 2; y < h - 2; y += step) {
    const line: P[] = [];
    for (let x = 2; x < w; x += 80) {
      const v = staff.getAt(x);
      if (v === null) continue;
      const off = v.y[2];
      let delta: number;
      if (!first) { first = off; delta = 0; } else delta = Math.trunc(off - first);
      const p: P = [x, y + delta];
      if (isPointOnImage(p, w, h)) line.push(p);
    }
    if (line.length > 2) {
      let s = 0;
      for (const p of line) s += p[1];
      const avg = s / line.length;
      span.push(line);
      optimal.push(line.map((p) => [p[0], Math.trunc(avg)]));
    }
  }
  return [span, optimal];
}

export function calculateDewarpTransformation(w: number, h: number, source: P[][], destination: P[][]): StaffDewarping {
  const complete = (lines: P[][]): P[] => {
    const l = lines.map((line) => [[0, line[0][1]] as P, ...line, [w, line[line.length - 1][1]] as P]);
    return [[0, 0], [w, 0], ...l.flat(), [0, h], [w, h]];
  };
  const t = new PiecewiseAffineTransform();
  t.estimate(complete(source), complete(destination));
  return new StaffDewarping(t);
}

export function dewarpStaffImage(image: Image, staff: Staff): StaffDewarping {
  try {
    const [span, optimal] = calculateSpanAndOptimalPoints(staff, image.w, image.h);
    return calculateDewarpTransformation(image.w, image.h, span, optimal);
  } catch {
    return new StaffDewarping(null);
  }
}
