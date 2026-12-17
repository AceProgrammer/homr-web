// Port of homr/autocrop.py: finds the paper in a photo and crops to it.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type CV, type Image, cropImage, cvtGray, f32, fromMat, median, medianF32, toMat } from './image';

// Light and shadows change the brightness of paper but hardly its color.
const maxChromaticityDifference = 0.07;

/** Median chromaticity (each channel divided by the channel sum, float32) of BGR pixels, per channel. */
function medianChromaticity(px: Uint8Array): number[] {
  const n = px.length / 3;
  const ch = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    const a = f32(px[i * 3] + 1), b = f32(px[i * 3 + 1] + 1), c = f32(px[i * 3 + 2] + 1);
    const s = f32(f32(a + b) + c);
    ch[0][i] = f32(a / s); ch[1][i] = f32(b / s); ch[2][i] = f32(c / s);
  }
  return ch.map(medianF32);
}

function isPaper(img: Image, x0: number, y0: number, x1: number, y1: number, paper: number[]): boolean {
  const strip = cropImage(img, Math.max(0, x0), Math.max(0, y0), Math.min(img.w, x1), Math.min(img.h, y1));
  if (strip.data.length === 0) return true;
  const c = medianChromaticity(strip.data);
  const d = f32(f32(Math.abs(f32(c[0] - paper[0])) + Math.abs(f32(c[1] - paper[1]))) + Math.abs(f32(c[2] - paper[2])));
  return d <= maxChromaticityDifference;
}

function keepSidesWithPaper(img: Image, box: [number, number, number, number], paper: number[]): [number, number, number, number] {
  const [x, y, w, h] = box;
  const keepLeft = isPaper(img, 0, y, x, y + h, paper);
  const keepRight = isPaper(img, x + w, y, img.w, y + h, paper);
  const keepTop = isPaper(img, x, 0, x + w, y, paper);
  const keepBottom = isPaper(img, x, y + h, x + w, img.h, paper);
  const left = keepLeft ? 0 : x;
  const top = keepTop ? 0 : y;
  const right = keepRight ? img.w : x + w;
  const bottom = keepBottom ? img.h : y + h;
  return [left, top, right - left, bottom - top];
}

function removeSurroundings(cv: CV, crop: Image, sheet: Int32Array, paper: Uint8Array): Image {
  // What is outside the convex hull of the sheet
  const beside = new cv.Mat(crop.h, crop.w, cv.CV_8UC1, new cv.Scalar(1));
  const pts = cv.matFromArray(sheet.length / 2, 1, cv.CV_32SC2, Array.from(sheet));
  const hull = new cv.Mat();
  cv.convexHull(pts, hull, false, true);
  const polys = new cv.MatVector();
  polys.push_back(hull);
  cv.fillPoly(beside, polys, new cv.Scalar(0));
  polys.delete(); hull.delete(); pts.delete();
  const besideSheet = new Uint8Array(beside.data);
  beside.delete();

  const n = paper.length / 3;
  const chans = [0, 1, 2].map((k) => { const a = new Uint8Array(n); for (let i = 0; i < n; i++) a[i] = paper[i * 3 + k]; return a; });
  const paperColor = chans.map((a) => median(a));
  const paperChroma = medianChromaticity(paper);

  // Single pixels are too noisy to compare their color
  const src = toMat(cv, crop), sm = new cv.Mat();
  cv.blur(src, sm, new cv.Size(7, 7));
  src.delete();
  const smooth = fromMat(sm);
  const paperMean = (paperColor[0] + paperColor[1] + paperColor[2]) / 3;
  const bg = new cv.Mat(crop.h, crop.w, cv.CV_8UC1);
  const bgd = bg.data as Uint8Array;
  for (let i = 0, p = 0; i < crop.w * crop.h; i++, p += 3) {
    const a = f32(smooth.data[p] + 1), b = f32(smooth.data[p + 1] + 1), c = f32(smooth.data[p + 2] + 1);
    const s = f32(f32(a + b) + c);
    const diff = f32(f32(Math.abs(f32(f32(a / s) - paperChroma[0])) + Math.abs(f32(f32(b / s) - paperChroma[1]))) + Math.abs(f32(f32(c / s) - paperChroma[2])));
    // The color of dark pixels is noise, e.g. ink in a shadow must stay
    const bright = (smooth.data[p] + smooth.data[p + 1] + smooth.data[p + 2]) / 3 > 0.25 * paperMean;
    bgd[i] = besideSheet[i] && bright && diff > maxChromaticityDifference ? 1 : 0;
  }
  // Also the pixels at the edge of the paper, which mix paper and background
  const k = cv.Mat.ones(5, 5, cv.CV_8U), dil = new cv.Mat();
  cv.dilate(bg, dil, k);
  bg.delete(); k.delete();
  const back = new Uint8Array(dil.data);
  dil.delete();
  const out = { ...crop, data: crop.data.slice() };
  const fill = paperColor.map((v) => Math.trunc(v));
  for (let i = 0; i < back.length; i++) {
    if (back[i] & besideSheet[i]) { out.data[i * 3] = fill[0]; out.data[i * 3 + 1] = fill[1]; out.data[i * 3 + 2] = fill[2]; }
  }
  return out;
}

/** Finds the largest contour, expected to be the paper, and crops the BGR image to it. Returns the crop and its top left corner. */
export function autocropWithOffset(cv: CV, img: Image): { image: Image; topLeft: [number, number] } {
  const same = { image: img, topLeft: [0, 0] as [number, number] };
  const gray = cvtGray(cv, img);
  // Histogram of the first channel (blue), as cv2.calcHist([img], [0], ...)
  const hist = new Float64Array(256);
  for (let i = 0; i < img.data.length; i += img.c) hist[img.data[i]]++;
  let dominant = 0;
  for (let v = 1; v < 256; v++) if (hist[v] > hist[dominant]) dominant = v;

  const g = toMat(cv, gray), thresh = new cv.Mat();
  cv.threshold(g, thresh, dominant - 30, 255, cv.THRESH_BINARY);
  g.delete();
  const k7 = cv.Mat.ones(7, 7, cv.CV_8U), k9 = cv.Mat.ones(9, 9, cv.CV_8U);
  const closed = new cv.Mat(), morph = new cv.Mat();
  cv.morphologyEx(thresh, closed, cv.MORPH_CLOSE, k7);
  cv.morphologyEx(closed, morph, cv.MORPH_ERODE, k9);
  k7.delete(); k9.delete(); closed.delete();
  const threshData = new Uint8Array(thresh.data);
  thresh.delete();

  const contours = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(morph, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  morph.delete(); hier.delete();
  let areaThresh = 0, big = -1;
  for (let i = 0; i < contours.size(); i++) {
    const c = contours.get(i);
    const area = cv.contourArea(c);
    if (area > areaThresh) { areaThresh = area; big = i; }
    c.delete();
  }
  if (big < 0) { contours.delete(); return same; }
  const bc = contours.get(big);
  const rect = cv.boundingRect(bc);
  const contour = new Int32Array(bc.data32S);
  bc.delete(); contours.delete();
  let { x, y, width: w, height: h } = rect;
  const W = img.w, H = img.h;
  // If we can't find a large contour, then we assume that the picture doesn't have page borders
  if (w < W * 0.25 || h < H * 0.25) return same;
  // A sample of the paper is enough to know its color
  const sample: number[] = [];
  let count = 0;
  for (let yy = y; yy < y + h; yy++) {
    for (let xx = x; xx < x + w; xx++) {
      if (threshData[yy * W + xx] > 0) {
        if (count % 10 === 0) { const p = (yy * W + xx) * 3; sample.push(img.data[p], img.data[p + 1], img.data[p + 2]); }
        count++;
      }
    }
  }
  if (!sample.length) return same;
  const paper = Uint8Array.from(sample);
  const paperChroma = medianChromaticity(paper);
  // The contour was eroded, keep a margin so that staffs at the edge of the paper stay
  const margin = Math.max(5, Math.floor(Math.max(W, H) / 100));
  const x0 = Math.max(0, x - margin), y0 = Math.max(0, y - margin);
  const x1 = Math.min(W, x + w + margin), y1 = Math.min(H, y + h + margin);
  [x, y, w, h] = keepSidesWithPaper(img, [x0, y0, x1 - x0, y1 - y0], paperChroma);
  if (x === 0 && y === 0 && w === W && h === H) return same;
  const crop = cropImage(img, x, y, x + w, y + h);
  const shifted = contour.map((v, i) => (i % 2 ? v - y : v - x));
  return { image: removeSurroundings(cv, crop, shifted, paper), topLeft: [x, y] };
}
