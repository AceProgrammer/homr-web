// OpenCV's Subdiv2D (Delaunay triangulation by incremental insertion), as homr's dewarping uses it.
// opencv.js does not include it. This follows OpenCV's subdivision2d.cpp step by step, so the
// triangles come out in the same order with the same corners, which matters because homr picks
// the first triangle that contains a point.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.

const f32 = Math.fround;
const FLT_EPSILON = 1.1920928955078125e-7;

const NEXT_AROUND_LEFT = 0x13;
const PREV_AROUND_ORG = 0x11;
const PREV_AROUND_DST = 0x33;
const PREV_AROUND_LEFT = 0x20;

const PTLOC_ERROR = -2;
const PTLOC_INSIDE = 0;
const PTLOC_VERTEX = 1;
const PTLOC_ON_EDGE = 2;

interface Vertex { x: number; y: number; firstEdge: number; type: number }
interface QuadEdge { next: [number, number, number, number]; pt: [number, number, number, number] }

const emptyEdge = (): QuadEdge => ({ next: [0, 0, 0, 0], pt: [0, 0, 0, 0] });
const quadEdge = (e: number): QuadEdge => ({ next: [e, e + 3, e + 2, e + 1], pt: [0, 0, 0, 0] });

function triangleArea(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function isPtInCircle3(p: Vertex, a: Vertex, b: Vertex, c: Vertex): number {
  const eps = FLT_EPSILON * 0.125;
  let val = (a.x * a.x + a.y * a.y) * triangleArea(b.x, b.y, c.x, c.y, p.x, p.y);
  val -= (b.x * b.x + b.y * b.y) * triangleArea(a.x, a.y, c.x, c.y, p.x, p.y);
  val += (c.x * c.x + c.y * c.y) * triangleArea(a.x, a.y, b.x, b.y, p.x, p.y);
  val -= (p.x * p.x + p.y * p.y) * triangleArea(a.x, a.y, b.x, b.y, c.x, c.y);
  return val > eps ? 1 : val < -eps ? -1 : 0;
}

export class Subdiv2D {
  private vtx: Vertex[] = [];
  private qedges: QuadEdge[] = [];
  private freeQEdge = 0;
  private freePoint = 0;
  private recentEdge = 0;
  private tlx = 0;
  private tly = 0;
  private brx = 0;
  private bry = 0;

  /** Subdiv2D(rect) with an integer rectangle (x, y, width, height). */
  constructor(x: number, y: number, w: number, h: number) {
    const big = f32(6 * Math.max(w, h));
    const rx = f32(x), ry = f32(y);
    this.tlx = rx; this.tly = ry;
    this.brx = f32(rx + w); this.bry = f32(ry + h);
    this.vtx = [{ x: 0, y: 0, firstEdge: 0, type: -1 }];
    this.qedges = [emptyEdge()];
    const pA = this.newPoint(f32(rx + big), ry);
    const pB = this.newPoint(rx, f32(ry + big));
    const pC = this.newPoint(f32(rx - big), f32(ry - big));
    const ab = this.newEdge(), bc = this.newEdge(), ca = this.newEdge();
    this.setEdgePoints(ab, pA, pB);
    this.setEdgePoints(bc, pB, pC);
    this.setEdgePoints(ca, pC, pA);
    this.splice(ab, ca ^ 2);
    this.splice(bc, ab ^ 2);
    this.splice(ca, bc ^ 2);
    this.recentEdge = ab;
  }

  private nextEdge(e: number): number { return this.qedges[e >> 2].next[e & 3]; }
  private rotateEdge(e: number, r: number): number { return (e & ~3) + ((e + r) & 3); }
  private getEdge(edge: number, type: number): number {
    const e = this.qedges[edge >> 2].next[(edge + type) & 3];
    return (e & ~3) + ((e + (type >> 4)) & 3);
  }
  private edgeOrg(e: number): number { return this.qedges[e >> 2].pt[e & 3]; }
  private edgeDst(e: number): number { return this.qedges[e >> 2].pt[(e + 2) & 3]; }

  private splice(a: number, b: number): void {
    const qa = this.qedges[a >> 2].next, qb = this.qedges[b >> 2].next;
    const aNext = qa[a & 3], bNext = qb[b & 3];
    const aRot = this.rotateEdge(aNext, 1), bRot = this.rotateEdge(bNext, 1);
    qa[a & 3] = bNext; qb[b & 3] = aNext;
    const qar = this.qedges[aRot >> 2].next, qbr = this.qedges[bRot >> 2].next;
    const t = qar[aRot & 3];
    qar[aRot & 3] = qbr[bRot & 3];
    qbr[bRot & 3] = t;
  }

  private setEdgePoints(e: number, org: number, dst: number): void {
    this.qedges[e >> 2].pt[e & 3] = org;
    this.qedges[e >> 2].pt[(e + 2) & 3] = dst;
    this.vtx[org].firstEdge = e;
    this.vtx[dst].firstEdge = e ^ 2;
  }

  private connectEdges(a: number, b: number): number {
    const e = this.newEdge();
    this.splice(e, this.getEdge(a, NEXT_AROUND_LEFT));
    this.splice(e ^ 2, b);
    this.setEdgePoints(e, this.edgeDst(a), this.edgeOrg(b));
    return e;
  }

  private swapEdges(e: number): void {
    const s = e ^ 2;
    const a = this.getEdge(e, PREV_AROUND_ORG), b = this.getEdge(s, PREV_AROUND_ORG);
    this.splice(e, a);
    this.splice(s, b);
    this.setEdgePoints(e, this.edgeDst(a), this.edgeDst(b));
    this.splice(e, this.getEdge(a, NEXT_AROUND_LEFT));
    this.splice(s, this.getEdge(b, NEXT_AROUND_LEFT));
  }

  private isRightOf(px: number, py: number, e: number): number {
    const o = this.vtx[this.edgeOrg(e)], d = this.vtx[this.edgeDst(e)];
    const a = triangleArea(px, py, d.x, d.y, o.x, o.y);
    return (a > 0 ? 1 : 0) - (a < 0 ? 1 : 0);
  }

  private newEdge(): number {
    if (this.freeQEdge <= 0) {
      this.qedges.push(emptyEdge());
      this.freeQEdge = this.qedges.length - 1;
    }
    const e = this.freeQEdge * 4;
    this.freeQEdge = this.qedges[e >> 2].next[1];
    this.qedges[e >> 2] = quadEdge(e);
    return e;
  }

  private deleteEdge(edge: number): void {
    this.splice(edge, this.getEdge(edge, PREV_AROUND_ORG));
    const s = edge ^ 2;
    this.splice(s, this.getEdge(s, PREV_AROUND_ORG));
    const q = edge >> 2;
    this.qedges[q].next[0] = 0;
    this.qedges[q].next[1] = this.freeQEdge;
    this.freeQEdge = q;
  }

  private newPoint(x: number, y: number): number {
    if (this.freePoint === 0) {
      this.vtx.push({ x: 0, y: 0, firstEdge: 0, type: -1 });
      this.freePoint = this.vtx.length - 1;
    }
    const v = this.freePoint;
    this.freePoint = this.vtx[v].firstEdge;
    this.vtx[v] = { x, y, firstEdge: 0, type: 0 };
    return v;
  }

  private locate(px: number, py: number): { location: number; edge: number; vertex: number } {
    let vertex = 0;
    const maxEdges = this.qedges.length * 4;
    if (this.qedges.length < 4) throw new Error('Subdivision is empty');
    if (px < this.tlx || py < this.tly || px >= this.brx || py >= this.bry) throw new Error('Point outside the subdivision');
    let edge = this.recentEdge;
    let location = PTLOC_ERROR;
    let rightOfCurr = this.isRightOf(px, py, edge);
    if (rightOfCurr > 0) { edge ^= 2; rightOfCurr = -rightOfCurr; }
    for (let i = 0; i < maxEdges; i++) {
      const onext = this.nextEdge(edge);
      const dprev = this.getEdge(edge, PREV_AROUND_DST);
      const rOnext = this.isRightOf(px, py, onext);
      const rDprev = this.isRightOf(px, py, dprev);
      if (rDprev > 0) {
        if (rOnext > 0 || (rOnext === 0 && rightOfCurr === 0)) { location = PTLOC_INSIDE; break; }
        rightOfCurr = rOnext; edge = onext;
      } else if (rOnext > 0) {
        if (rDprev === 0 && rightOfCurr === 0) { location = PTLOC_INSIDE; break; }
        rightOfCurr = rDprev; edge = dprev;
      } else {
        const d = this.vtx[this.edgeDst(onext)];
        if (rightOfCurr === 0 && this.isRightOf(d.x, d.y, edge) >= 0) edge ^= 2;
        else { rightOfCurr = rOnext; edge = onext; }
      }
    }
    this.recentEdge = edge;
    if (location === PTLOC_INSIDE) {
      const o = this.vtx[this.edgeOrg(edge)], d = this.vtx[this.edgeDst(edge)];
      const t1 = Math.abs(f32(px - o.x)) + Math.abs(f32(py - o.y));
      const t2 = Math.abs(f32(px - d.x)) + Math.abs(f32(py - d.y));
      const t3 = Math.abs(f32(o.x - d.x)) + Math.abs(f32(o.y - d.y));
      if (t1 < FLT_EPSILON) { location = PTLOC_VERTEX; vertex = this.edgeOrg(edge); edge = 0; }
      else if (t2 < FLT_EPSILON) { location = PTLOC_VERTEX; vertex = this.edgeDst(edge); edge = 0; }
      else if ((t1 < t3 || t2 < t3) && Math.abs(triangleArea(px, py, o.x, o.y, d.x, d.y)) < FLT_EPSILON) { location = PTLOC_ON_EDGE; vertex = 0; }
    }
    if (location === PTLOC_ERROR) { edge = 0; vertex = 0; }
    return { location, edge, vertex };
  }

  /** Inserts a point (rounded to float32, as Point2f does) and returns its vertex id. */
  insert(x: number, y: number): number {
    const px = f32(x), py = f32(y);
    const loc = this.locate(px, py);
    let currEdge = loc.edge;
    if (loc.location === PTLOC_ERROR) throw new Error('Subdiv2D: point could not be located');
    if (loc.location === PTLOC_VERTEX) return loc.vertex;
    if (loc.location === PTLOC_ON_EDGE) {
      const deleted = currEdge;
      this.recentEdge = currEdge = this.getEdge(currEdge, PREV_AROUND_ORG);
      this.deleteEdge(deleted);
    }
    if (currEdge === 0) throw new Error('Subdiv2D: no edge');
    const currPoint = this.newPoint(px, py);
    let baseEdge = this.newEdge();
    const firstPoint = this.edgeOrg(currEdge);
    this.setEdgePoints(baseEdge, firstPoint, currPoint);
    this.splice(baseEdge, currEdge);
    do {
      baseEdge = this.connectEdges(currEdge, baseEdge ^ 2);
      currEdge = this.getEdge(baseEdge, PREV_AROUND_ORG);
    } while (this.edgeDst(currEdge) !== firstPoint);
    currEdge = this.getEdge(baseEdge, PREV_AROUND_ORG);
    const maxEdges = this.qedges.length * 4;
    for (let i = 0; i < maxEdges; i++) {
      const temp = this.getEdge(currEdge, PREV_AROUND_ORG);
      const tempDst = this.edgeDst(temp), currOrg = this.edgeOrg(currEdge), currDst = this.edgeDst(currEdge);
      const t = this.vtx[tempDst];
      if (this.isRightOf(t.x, t.y, currEdge) > 0 && isPtInCircle3(this.vtx[currOrg], t, this.vtx[currDst], this.vtx[currPoint]) < 0) {
        this.swapEdges(currEdge);
        currEdge = this.getEdge(currEdge, PREV_AROUND_ORG);
      } else if (currOrg === firstPoint) {
        break;
      } else {
        currEdge = this.getEdge(this.nextEdge(currEdge), PREV_AROUND_LEFT);
      }
    }
    return currPoint;
  }

  /** getTriangleList: the triangles inside the rectangle, as [x1, y1, x2, y2, x3, y3] in float32. */
  getTriangleList(): number[][] {
    const out: number[][] = [];
    const total = this.qedges.length * 4;
    const mask = new Uint8Array(total);
    const rw = f32(this.brx - this.tlx), rh = f32(this.bry - this.tly);
    const right = f32(this.tlx + rw), bottom = f32(this.tly + rh);
    const inside = (v: Vertex) => this.tlx <= v.x && v.x < right && this.tly <= v.y && v.y < bottom;
    for (let i = 4; i < total; i += 2) {
      if (mask[i]) continue;
      const a = this.vtx[this.edgeOrg(i)];
      if (!inside(a)) continue;
      const eb = this.getEdge(i, NEXT_AROUND_LEFT);
      const b = this.vtx[this.edgeOrg(eb)];
      if (!inside(b)) continue;
      const ec = this.getEdge(eb, NEXT_AROUND_LEFT);
      const c = this.vtx[this.edgeOrg(ec)];
      if (!inside(c)) continue;
      mask[i] = 1; mask[eb] = 1; mask[ec] = 1;
      out.push([a.x, a.y, b.x, b.y, c.x, c.y]);
    }
    return out;
  }
}
