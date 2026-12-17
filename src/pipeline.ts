// The first part of homr/main.py (load_and_preprocess_predictions): from a photo to the cleaned segmentation.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { autocropWithOffset } from './autocrop';
import { type CV, type Image } from './image';
import { resizeImage } from './resize';
import { type InputPredictions, type OnnxModel, applyClahe, cvResize, filterPredictions, makeLinesStronger, segment } from './segnet';

export type Point = [number, number];
export type PointMapping = (p: Point) => Point;

export interface Prepared {
  predictions: InputPredictions;
  /** Takes a point of the predictions back to the input image. */
  toInputImage: PointMapping;
}

/** BGR photo in, segmentation of the page out. */
export async function loadAndPreprocessPredictions(cv: CV, segnet: OnnxModel, input: Image, onProgress?: (done: number, total: number) => void): Promise<Prepared> {
  const { image: cropped, topLeft } = autocropWithOffset(cv, input);
  const resized = resizeImage(cropped);
  const preprocessed = applyClahe(cv, resized);
  const seg = await segment(segnet, preprocessed, onProgress);
  const w = seg.staff.w, h = seg.staff.h;
  let predictions: InputPredictions = {
    original: cvResize(cv, resized, w, h),
    preprocessed: cvResize(cv, preprocessed, w, h),
    notehead: seg.notehead,
    symbols: seg.symbols,
    staff: seg.staff,
    clefsKeys: seg.clefsKeys,
    stemsRest: seg.stemsRests,
  };
  const sx = w / cropped.w, sy = h / cropped.h;
  const toInputImage: PointMapping = ([x, y]) => [x / sx + topLeft[0], y / sy + topLeft[1]];
  predictions = filterPredictions(predictions);
  predictions.staff = makeLinesStronger(cv, predictions.staff, 1, 2);
  return { predictions, toInputImage };
}
