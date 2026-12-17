// Finds which float arithmetic reproduces cv2.warpAffine (linear, gray, constant border).
import fs from 'node:fs';
const f = Math.fround;
function fmaf(a: number, b: number, c: number): number {
  const p = a * b, s = p + c, bb = s - p, e = (p - (s - bb)) + (c - bb);
  const r = f(s);
  if (e !== 0) {
    const d = s - r, n = r + 2 * d;
    if (d !== 0 && f(n) === n && Math.sign(e) === Math.sign(d)) return n;
  }
  return r;
}
const rint = (v: number) => { const r = Math.round(v); return (Math.abs(v % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };
type Mode = { coordTail: string; interpTail: string; row?: string; vc?: string; vi?: string };
function warp(src: number[][], M: number[], dw: number, dh: number, uf: number, mode: Mode): number[][] {
  const I = M.slice();
  let D = I[0] * I[4] - I[1] * I[3];
  D = D !== 0 ? 1 / D : 0;
  const a11 = I[4] * D, a22 = I[0] * D;
  I[0] = a11; I[1] *= -D; I[3] *= -D; I[4] = a22;
  const b1 = -I[0] * I[2] - I[1] * I[5], b2 = -I[3] * I[2] - I[4] * I[5];
  I[2] = b1; I[5] = b2;
  const m = I.map(f), H = src.length, W = src[0].length, bv = 1;
  const out: number[][] = [];
  for (let y = 0; y < dh; y++) {
    const row: number[] = [];
    const Mx = mode.row === 'fma' ? fmaf(y, m[1], m[2]) : f(f(y * m[1]) + m[2]), My = mode.row === 'fma' ? fmaf(y, m[4], m[5]) : f(f(y * m[4]) + m[5]);
    const vecEnd = uf ? dw - (dw % uf) : 0;
    for (let x = 0; x < dw; x++) {
      const vec = x < vecEnd;
      let sx: number, sy: number;
      if (vec && mode.vc === 'plain') { sx = f(f(m[0] * x) + Mx); sy = f(f(m[3] * x) + My); }
      else if (vec || mode.coordTail === 'fma') { sx = fmaf(m[0], x, Mx); sy = fmaf(m[3], x, My); }
      else if (mode.coordTail === 'plain') { sx = f(f(f(x * m[0]) + f(y * m[1])) + m[2]); sy = f(f(f(x * m[3]) + f(y * m[4])) + m[5]); }
      else if (mode.coordTail === 'fmaY') { sx = f(fmaf(y, m[1], f(x * m[0])) + m[2]); sy = f(fmaf(y, m[4], f(x * m[3])) + m[5]); }
      else { sx = f(fmaf(x, m[0], f(y * m[1])) + m[2]); sy = f(fmaf(x, m[3], f(y * m[4])) + m[5]); }
      const ix = Math.floor(sx), iy = Math.floor(sy);
      const ax = f(sx - ix), ay = f(sy - iy);
      if (ix + 1 < 0 || ix + 1 >= W + 1 || iy + 1 < 0 || iy + 1 >= H + 1) { row.push(bv); continue; }
      const px = (yy: number, xx: number) => (xx >= 0 && xx < W && yy >= 0 && yy < H ? src[yy][xx] : bv);
      const p00 = px(iy, ix), p01 = px(iy, ix + 1), p10 = px(iy + 1, ix), p11 = px(iy + 1, ix + 1);
      let v: number;
      if (vec && mode.vi === 'plain') {
        const v0 = f(f(ax * (p01 - p00)) + p00), v1 = f(f(ax * (p11 - p10)) + p10);
        v = f(f(ay * f(v1 - v0)) + v0);
      } else if (vec || mode.interpTail === 'fma') {
        const v0 = fmaf(ax, p01 - p00, p00), v1 = fmaf(ax, p11 - p10, p10);
        v = fmaf(ay, f(v1 - v0), v0);
      } else {
        const v0 = f(p00 + f(ax * (p01 - p00))), v1 = f(p10 + f(ax * (p11 - p10)));
        v = f(v0 + f(ay * f(v1 - v0)));
      }
      row.push(Math.max(0, Math.min(255, rint(v))));
    }
    out.push(row);
  }
  return out;
}
const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
for (const row of ['plain', 'fma']) for (const uf of [8, 16, 32]) for (const coordTail of ['fma', 'plain', 'fmaX', 'fmaY']) for (const interpTail of ['fma', 'plain']) for (const vc of ['fma','plain']) for (const vi of ['fma','plain']) {
  let bad = 0, badPx = 0;
  for (const c of cases) {
    const o = warp(c.src, c.M.flat(), c.dw, c.dh, uf, { coordTail, interpTail, row, vc, vi });
    let n = 0;
    o.forEach((r, y) => r.forEach((v, x) => { if (v !== c.out[y][x]) n++; }));
    if (n) { bad++; badPx += n; }
  }
  console.log(`vc ${vc} vi ${vi} row ${row} uf ${uf} coords ${coordTail} interp ${interpTail}: ${bad} of ${cases.length} cases differ, ${badPx} px`);
}
// details for the best mode
for (const [k, c] of cases.entries()) {
  const o = warp(c.src, c.M.flat(), c.dw, c.dh, 16, { coordTail: 'fma', interpTail: 'fma', row: 'fma' });
  o.forEach((r, y) => r.forEach((v, x) => { if (v !== c.out[y][x]) console.log(`case ${k} dw ${c.dw} x ${x} y ${y} mine ${v} cv ${c.out[y][x]} tail ${x >= c.dw - (c.dw % 16)}`); }));
}
