// predict_symbols from homr/main.py and prepare_bar_line_image, detect_bar_lines from homr/bar_line_detection.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type BoundingEllipse, type RotatedBoundingBox, createBoundingEllipses, createRotatedBoundingBoxes } from './boxes';
import * as constants from './constants';
import { type Image, fromMat, getCv, toMat } from './image';
import type { InputPredictions } from './segnet';

export interface PredictedSymbols {
  noteheads: BoundingEllipse[];
  staffFragments: RotatedBoundingBox[];
  clefsKeys: RotatedBoundingBox[];
  stemsRest: RotatedBoundingBox[];
  barLines: RotatedBoundingBox[];
}

export function prepareBarLineImage(img: Image): Image {
  const cv = getCv();
  const k = cv.Mat.ones(5, 3, cv.CV_8U), src = toMat(cv, img), dst = new cv.Mat();
  cv.dilate(src, dst, k);
  k.delete(); src.delete();
  return fromMat(dst);
}

export function predictSymbols(p: InputPredictions): PredictedSymbols {
  const noteheads = createBoundingEllipses(p.notehead, { minSize: [4, 4] });
  const staffFragments = createRotatedBoundingBoxes(p.staff, { skipMerging: true, minSize: [5, 1], maxSize: [10000, 100] });
  const clefsKeys = createRotatedBoundingBoxes(p.clefsKeys, { minSize: [20, 40], maxSize: [1000, 1000] });
  const stemsRest = createRotatedBoundingBoxes(p.stemsRest);
  const barLines = createRotatedBoundingBoxes(prepareBarLineImage(p.stemsRest), { skipMerging: true, minSize: [1, 5] });
  return { noteheads, staffFragments, clefsKeys, stemsRest, barLines };
}

/** Keeps the bar line candidates of a bar line's size. */
export function detectBarLines(barLines: RotatedBoundingBox[], unitSize: number): RotatedBoundingBox[] {
  return barLines.filter((b) => !(b.size[1] < constants.barLineMinHeight(unitSize)) && !(b.size[0] > constants.barLineMaxWidth(unitSize)));
}
