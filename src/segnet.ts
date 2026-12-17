// Port of homr/segmentation/inference_segnet.py, homr/color_adjust.py and homr/noise_filtering.py,
// and of make_lines_stronger from homr/staff_detection.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type CV, type Image, cvtGray, fromMat, newImage, toMat } from './image';

/** Runs one ONNX model: takes named float32 inputs, returns named outputs. Supplied by whoever loads onnxruntime-web. */
export interface OnnxModel {
  run(inputs: Record<string, { data: Float32Array | BigInt64Array | Int32Array; dims: number[]; type?: string }>): Promise<Record<string, { data: Float32Array | BigInt64Array | Int32Array; dims: number[] }>>;
}

export function applyClahe(cv: CV, img: Image): Image {
  const gray = cvtGray(cv, img);
  const src = toMat(cv, gray), dst = new cv.Mat();
  const clahe = new cv.CLAHE(1.0, new cv.Size(8, 8));
  clahe.apply(src, dst);
  clahe.delete(); src.delete();
  return fromMat(dst);
}

/** The five masks (0 or 1) that the segmentation model finds. */
export interface Segmentation {
  staff: Image;
  symbols: Image;
  stemsRests: Image;
  notehead: Image;
  clefsKeys: Image;
}

/** Labels every pixel of a grayscale page with homr's segmentation model, in 320 pixel squares. */
export async function segment(model: OnnxModel, gray: Image, onProgress?: (done: number, total: number) => void, batchSize = 8, stepSize = 320, win = 320): Promise<Segmentation> {
  const { w, h } = gray;
  const spots: [number, number][] = [];
  for (let yl = 0; yl < Math.max(h, win); yl += stepSize) {
    const y = Math.min(yl, h - win);
    for (let xl = 0; xl < Math.max(w, win); xl += stepSize) spots.push([y, Math.min(xl, w - win)]);
  }
  const plane = win * win;
  const labels: Uint8Array[] = [];
  for (let i = 0; i < spots.length; i += batchSize) {
    const group = spots.slice(i, i + batchSize), n = group.length;
    const x = new Float32Array(n * 3 * plane).fill(255);
    group.forEach(([y0, x0], j) => {
      const ya = Math.max(y0, 0), xa = Math.max(x0, 0);
      const yb = Math.min(y0 + win, h), xb = Math.min(x0 + win, w);
      for (let sy = ya; sy < yb; sy++) {
        for (let sx = xa; sx < xb; sx++) {
          const v = gray.data[sy * w + sx], o = (sy - ya) * win + (sx - xa);
          x[j * 3 * plane + o] = v; x[(j * 3 + 1) * plane + o] = v; x[(j * 3 + 2) * plane + o] = v;
        }
      }
    });
    const out = (await model.run({ input: { data: x, dims: [n, 3, win, win], type: 'float32' } })).output;
    const C = out.dims[1], d = out.data as Float32Array;
    for (let j = 0; j < n; j++) {
      const lab = new Uint8Array(plane);
      for (let p = 0; p < plane; p++) {
        let best = 0, bv = d[j * C * plane + p];
        for (let c = 1; c < C; c++) { const v = d[(j * C + c) * plane + p]; if (v > bv) { bv = v; best = c; } }
        lab[p] = best;
      }
      labels.push(lab);
    }
    onProgress?.(Math.min(i + batchSize, spots.length), spots.length);
  }
  // merge_patches: overlapping squares average their labels (as numbers) and the result is truncated
  const sum = new Float32Array(w * h), weight = new Float32Array(w * h);
  let idx = 0;
  for (let iy = 0; iy < h; iy += stepSize) {
    const y = Math.min(iy, h - win), y0 = Math.max(y, 0), y1 = Math.min(y + win, h);
    for (let ix = 0; ix < w; ix += stepSize) {
      const x = Math.min(ix, w - win), x0 = Math.max(x, 0), x1 = Math.min(x + win, w);
      const lab = labels[idx++];
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) {
          const o = yy * w + xx;
          sum[o] = Math.fround(sum[o] + lab[(yy - y0) * win + (xx - x0)]);
          weight[o] = Math.fround(weight[o] + 1);
        }
      }
    }
  }
  const masks = [1, 2, 3, 4, 5].map(() => newImage(w, h, 1));
  for (let o = 0; o < w * h; o++) {
    const m = Math.trunc(Math.fround(sum[o] / (weight[o] || 1)));
    if (m >= 1 && m <= 5) masks[m - 1].data[o] = 1;
  }
  const [stemsRests, notehead, clefsKeys, staff, symbols] = masks;
  return { staff, symbols, stemsRests, notehead, clefsKeys };
}

/** What the segmentation found, with the page images at the same size (homr's InputPredictions). */
export interface InputPredictions {
  original: Image;
  preprocessed: Image;
  notehead: Image;
  symbols: Image;
  staff: Image;
  clefsKeys: Image;
  stemsRest: Image;
}

const imageNoiseLimit = 50;

function estimateNoise(g: Uint8Array, W: number, x0: number, y0: number, w: number, h: number): number {
  // Sum of |filter2D(tile, [[1,-2,1],[-2,4,-2],[1,-2,1]])| with the border reflected (BORDER_REFLECT_101) inside the tile
  const at = (x: number, y: number): number => {
    if (x < 0) x = w > 1 ? -x : 0; else if (x >= w) x = w > 1 ? 2 * w - x - 2 : 0;
    if (y < 0) y = h > 1 ? -y : 0; else if (y >= h) y = h > 1 ? 2 * h - y - 2 : 0;
    return g[(y0 + y) * W + x0 + x];
  };
  const K = [1, -2, 1, -2, 4, -2, 1, -2, 1];
  let total = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += K[(dy + 1) * 3 + dx + 1] * at(x + dx, y + dy);
      total += Math.abs(s);
    }
  }
  return total / (h * w);
}

function andMask(img: Image, mask: Uint8Array): Image {
  const out = newImage(img.w, img.h, img.c);
  for (let i = 0; i < mask.length; i++) if (mask[i]) for (let ch = 0; ch < img.c; ch++) out.data[i * img.c + ch] = img.data[i * img.c + ch];
  return out;
}

/** Removes the parts of the page where the staff lines are just noise (noise_filtering.filter_predictions). */
export function filterPredictions(p: InputPredictions): InputPredictions {
  const W = p.staff.w, H = p.staff.h;
  const g = new Uint8Array(W * H);
  for (let i = 0; i < g.length; i++) g[i] = (255 * p.staff.data[i]) & 255;
  const M = Math.floor(H / 20), N = Math.floor(W / 20);
  const rows = Math.ceil(H / M), cols = Math.ceil(W / N);
  const grid = new Uint8Array(rows * cols);
  for (let i = 0, y1 = 0; y1 < H; i++, y1 += M) {
    for (let j = 0, x1 = 0; x1 < W; j++, x1 += N) {
      const noise = estimateNoise(g, W, x1, y1, Math.min(N, W - x1), Math.min(M, H - y1));
      grid[i * cols + j] = Math.trunc(noise) & 255;
    }
  }
  const mask = new Uint8Array(W * H);
  let filtered = 0, total = 0;
  for (let i = 0, y1 = 0; y1 < H; i++, y1 += M) {
    for (let j = 0, x1 = 0; x1 < W; j++, x1 += N) {
      const noise = grid[i * cols + j];
      const nb: number[] = [];
      if (i > 0) nb.push(grid[(i - 1) * cols + j]);
      if (j > 0) nb.push(grid[i * cols + j - 1]);
      if (i < rows - 1) nb.push(grid[(i + 1) * cols + j]);
      if (j < cols - 1) nb.push(grid[i * cols + j + 1]);
      if (noise > imageNoiseLimit && nb.some((v) => v > imageNoiseLimit)) {
        filtered++;
      } else {
        for (let y = y1; y < Math.min(y1 + M, H); y++) mask.fill(255, y * W + x1, y * W + Math.min(x1 + N, W));
      }
      total++;
    }
  }
  if (filtered / total > 0.5 || filtered === 0) return p;
  return {
    original: andMask(p.original, mask),
    preprocessed: andMask(p.preprocessed, mask),
    notehead: andMask(p.notehead, mask),
    symbols: andMask(p.symbols, mask),
    staff: andMask(p.staff, mask),
    clefsKeys: andMask(p.clefsKeys, mask),
    stemsRest: andMask(p.stemsRest, mask),
  };
}

/** staff_detection.make_lines_stronger: dilates with an elliptic kernel and makes the mask 0 or 1 again. */
export function makeLinesStronger(cv: CV, img: Image, kw: number, kh: number): Image {
  const k = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(kw, kh));
  const src = toMat(cv, img), dil = new cv.Mat();
  cv.dilate(src, dil, k);
  k.delete(); src.delete();
  const out = fromMat(dil);
  for (let i = 0; i < out.data.length; i++) out.data[i] = out.data[i] > 0.1 ? 1 : 0;
  return out;
}

/** cv2.resize with the default bilinear interpolation. */
export function cvResize(cv: CV, img: Image, w: number, h: number): Image {
  if (img.w === w && img.h === h) return { ...img, data: img.data.slice() };
  const src = toMat(cv, img), dst = new cv.Mat();
  cv.resize(src, dst, new cv.Size(w, h));
  src.delete();
  return fromMat(dst);
}
