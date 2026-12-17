// Images as plain arrays, and the bridge to opencv.js.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.

/** opencv.js, passed in by whoever runs the reader (it is part of the downloaded music reader). */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type CV = any;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Mat = any;

/** An 8 bit image, rows top to bottom, channels interleaved (3 channels are in BGR order, as in homr). */
export interface Image {
  w: number;
  h: number;
  c: number;
  data: Uint8Array;
}

export function newImage(w: number, h: number, c: number, fill = 0): Image {
  const data = new Uint8Array(w * h * c);
  if (fill) data.fill(fill);
  return { w, h, c, data };
}

export function cloneImage(img: Image): Image {
  return { w: img.w, h: img.h, c: img.c, data: img.data.slice() };
}

/** img[y0:y1, x0:x1] as a new image. */
export function cropImage(img: Image, x0: number, y0: number, x1: number, y1: number): Image {
  const w = Math.max(0, x1 - x0), h = Math.max(0, y1 - y0), c = img.c;
  const out = newImage(w, h, c);
  for (let y = 0; y < h; y++) {
    const s = ((y0 + y) * img.w + x0) * c;
    out.data.set(img.data.subarray(s, s + w * c), y * w * c);
  }
  return out;
}

export function toMat(cv: CV, img: Image): Mat {
  const type = img.c === 1 ? cv.CV_8UC1 : img.c === 3 ? cv.CV_8UC3 : cv.CV_8UC4;
  const m = new cv.Mat(img.h, img.w, type);
  m.data.set(img.data);
  return m;
}

/** Copies an 8 bit Mat into an Image and deletes the Mat. */
export function fromMat(m: Mat, keep = false): Image {
  const img: Image = { w: m.cols, h: m.rows, c: m.channels(), data: new Uint8Array(m.data) };
  if (!keep) m.delete();
  return img;
}

/** Runs f with Mats that are deleted afterwards. */
export function withMats<T>(mats: Mat[], f: () => T): T {
  try {
    return f();
  } finally {
    for (const m of mats) if (m && !m.isDeleted()) m.delete();
  }
}

export function cvtGray(cv: CV, img: Image): Image {
  if (img.c === 1) return img;
  const src = toMat(cv, img), dst = new cv.Mat();
  cv.cvtColor(src, dst, img.c === 3 ? cv.COLOR_BGR2GRAY : cv.COLOR_BGRA2GRAY);
  src.delete();
  return fromMat(dst);
}

/** Float32 rounding, so sums match numpy's float32 arithmetic. */
export const f32 = Math.fround;

/** numpy's median of float32 values (the mean of the two middle values in float32). */
export function medianF32(values: Float32Array): number {
  const n = values.length;
  if (!n) return NaN;
  const s = values.slice().sort();
  const m = n >> 1;
  return n % 2 ? s[m] : f32(f32(s[m - 1] + s[m]) / 2);
}

/** numpy's median of integers or float64 values (float64 result). */
export function median(values: ArrayLike<number>): number {
  const n = values.length;
  if (!n) return NaN;
  const s = Float64Array.from(values).sort();
  const m = n >> 1;
  return n % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Python's round() for floats: halves go to the even neighbour. */
export function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

let cvInstance: CV | undefined;
/** Hands opencv.js to the reader once, before anything else runs. */
export function useCv(cv: CV): void { cvInstance = cv; }
export function getCv(): CV {
  if (!cvInstance) throw new Error('opencv.js is not loaded');
  return cvInstance;
}
