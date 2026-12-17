// Port of homr/resize.py, with Pillow's bicubic resampling (Resample.c) written out so the result
// matches PIL.Image.resize exactly.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type Image, newImage, pyRound } from './image';

const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;

function bicubic(x: number): number {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

interface Coeffs { ksize: number; bounds: Int32Array; kk: Int32Array }

function precomputeCoeffs(inSize: number, outSize: number): Coeffs {
  const scale = inSize / outSize;
  const filterscale = Math.max(1, scale);
  const support = 2 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const pre = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let ww = 0;
    const ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = xx * ksize;
    for (let x = 0; x < xmax; x++) {
      const w = bicubic((x + xmin - center + 0.5) * ss);
      pre[k + x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) if (ww !== 0) pre[k + x] /= ww;
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  const kk = new Int32Array(pre.length);
  for (let i = 0; i < pre.length; i++) kk[i] = pre[i] < 0 ? Math.trunc(-0.5 + pre[i] * ONE) : Math.trunc(0.5 + pre[i] * ONE);
  return { ksize, bounds, kk };
}

function clip8(v: number): number {
  if (v >= ONE * 256) return 255;
  if (v <= 0) return 0;
  return Math.floor(v / ONE);
}

/** PIL.Image.resize(size) with the default bicubic filter, for an 8 bit image of 1 to 4 channels. */
export function pilResize(img: Image, outW: number, outH: number): Image {
  const c = img.c;
  const needH = outW !== img.w, needV = outH !== img.h;
  const hz = precomputeCoeffs(img.w, outW);
  const vt = precomputeCoeffs(img.h, outH);
  let src = img;
  const vb = vt.bounds.slice();
  if (needH) {
    const first = vt.bounds[0];
    const last = vt.bounds[outH * 2 - 2] + vt.bounds[outH * 2 - 1];
    for (let i = 0; i < outH; i++) vb[i * 2] -= first;
    const rows = needV ? last - first : img.h;
    const off = needV ? first : 0;
    const tmp = newImage(outW, rows, c);
    const acc = new Float64Array(c);
    for (let yy = 0; yy < rows; yy++) {
      const row = (yy + off) * img.w * c;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = hz.bounds[xx * 2], xmax = hz.bounds[xx * 2 + 1], k = xx * hz.ksize;
        acc.fill(ONE / 2);
        for (let x = 0; x < xmax; x++) {
          const w = hz.kk[k + x], p = row + (x + xmin) * c;
          for (let ch = 0; ch < c; ch++) acc[ch] += img.data[p + ch] * w;
        }
        const o = (yy * outW + xx) * c;
        for (let ch = 0; ch < c; ch++) tmp.data[o + ch] = clip8(acc[ch]);
      }
    }
    src = tmp;
  }
  if (!needV) return src;
  const out = newImage(outW, outH, c);
  const acc = new Float64Array(c);
  const rowLen = outW * c;
  for (let yy = 0; yy < outH; yy++) {
    const ymin = vb[yy * 2], ymax = vb[yy * 2 + 1], k = yy * vt.ksize;
    for (let xx = 0; xx < outW; xx++) {
      acc.fill(ONE / 2);
      for (let y = 0; y < ymax; y++) {
        const w = vt.kk[k + y], p = (y + ymin) * rowLen + xx * c;
        for (let ch = 0; ch < c; ch++) acc[ch] += src.data[p + ch] * w;
      }
      const o = (yy * outW + xx) * c;
      for (let ch = 0; ch < c; ch++) out.data[o + ch] = clip8(acc[ch]);
    }
  }
  return out;
}

/** Target a fixed width of 1920 pixels while preserving the aspect ratio. */
export function calcTargetImageSize(width: number, height: number): [number, number] {
  const target = 1920;
  if (width === target) return [width, height];
  return [target, pyRound(height * (target / width))];
}

export function resizeImage(img: Image): Image {
  const [w, h] = calcTargetImageSize(img.w, img.h);
  if (w === img.w && h === img.h) return img;
  return pilResize(img, w, h);
}
