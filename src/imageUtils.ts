// Port of homr/image_utils.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type Image, cropImage, pyRound } from './image';

const limit = (n: number, v: number): number => Math.max(0, Math.min(n - 1, pyRound(v)));

/** Crops to the rectangle (clamped to the image, right and bottom edge excluded) and returns its top left. */
export function cropImageAndReturnNewTop(image: Image, x1: number, y1: number, x2: number, y2: number): [Image, [number, number]] {
  const xa = limit(image.w, Math.min(x1, x2)), ya = limit(image.h, Math.min(y1, y2));
  const xb = limit(image.w, Math.max(x1, x2)), yb = limit(image.h, Math.max(y1, y2));
  return [cropImage(image, xa, ya, Math.max(xa, xb), Math.max(ya, yb)), [xa, ya]];
}

export function cropImageTo(image: Image, x1: number, y1: number, x2: number, y2: number): Image {
  return cropImageAndReturnNewTop(image, x1, y1, x2, y2)[0];
}
