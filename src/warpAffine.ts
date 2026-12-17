// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
//
// cv2.warpAffine for one-channel 8-bit images, linear interpolation and a constant border.
// It reproduces OpenCV 5.1.0's own kernel (warpAffineLinearInvoker_8UC1) bit for bit, including
// its float32 fused multiply-adds. Intel IPP builds of OpenCV can differ from it by 1 on a few pixels.

const f = Math.fround;

/** float32 a*b+c with one rounding, as a hardware FMA gives it. a, b, c must be float32 values. */
export function fmaf(a: number, b: number, c: number): number {
  const p = a * b; // exact in double
  const s = p + c;
  const bb = s - p;
  const e = (p - (s - bb)) + (c - bb); // the part of p+c that s lost
  const r = f(s);
  if (e !== 0) {
    // s sits exactly half way between two floats only when rounding p+c to double hid the true side
    const d = s - r, n = r + 2 * d;
    if (d !== 0 && f(n) === n && Math.sign(e) === Math.sign(d)) return n;
  }
  return r;
}

/** Rounds half to even, as the CPU's float to int conversion does. */
function rint(v: number): number {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/**
 * Warps a gray 8-bit image (row-major, `sw` by `sh`) with the forward affine matrix `M` (2x3, row-major,
 * as given to cv2.warpAffine) into a new `dw` by `dh` image. Pixels whose source is outside get `border`.
 */
export function warpAffineGray(src: Uint8Array, sw: number, sh: number, M: ArrayLike<number>, dw: number, dh: number, border: number): Uint8Array {
  // cv::warpAffine inverts the matrix in double first
  const I = [M[0], M[1], M[2], M[3], M[4], M[5]];
  let D = I[0] * I[4] - I[1] * I[3];
  D = D !== 0 ? 1 / D : 0;
  const a11 = I[4] * D, a22 = I[0] * D;
  I[0] = a11; I[1] *= -D; I[3] *= -D; I[4] = a22;
  const b1 = -I[0] * I[2] - I[1] * I[5], b2 = -I[3] * I[2] - I[4] * I[5];
  I[2] = b1; I[5] = b2;
  const m = I.map(f);
  const bv = Math.max(0, Math.min(255, rint(border)));
  const out = new Uint8Array(dw * dh);
  const px = (yy: number, xx: number) => (xx >= 0 && xx < sw && yy >= 0 && yy < sh ? src[yy * sw + xx] : bv);
  // OpenCV's x86 build (AVX2) does 16 pixels at a time, then the last few one by one with other rounding.
  const vecEnd = dw - (dw % 16);
  for (let y = 0; y < dh; y++) {
    const Mx = f(f(y * m[1]) + m[2]), My = f(f(y * m[4]) + m[5]);
    const yx = f(y * m[1]), yy = f(y * m[4]);
    for (let x = 0; x < dw; x++) {
      const vec = x < vecEnd;
      const sx = vec ? fmaf(m[0], x, Mx) : f(fmaf(x, m[0], yx) + m[2]);
      const sy = vec ? fmaf(m[3], x, My) : f(fmaf(x, m[3], yy) + m[5]);
      const ix = Math.floor(sx), iy = Math.floor(sy);
      let v: number;
      if (ix + 1 < 0 || ix + 1 >= sw + 1 || iy + 1 < 0 || iy + 1 >= sh + 1) v = bv;
      else {
        const ax = f(sx - ix), ay = f(sy - iy);
        const p00 = px(iy, ix), p01 = px(iy, ix + 1), p10 = px(iy + 1, ix), p11 = px(iy + 1, ix + 1);
        const v0 = fmaf(ax, p01 - p00, p00), v1 = fmaf(ax, p11 - p10, p10);
        v = Math.max(0, Math.min(255, rint(fmaf(ay, f(v1 - v0), v0))));
      }
      out[y * dw + x] = v;
    }
  }
  return out;
}
