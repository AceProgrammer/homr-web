// Port of homr/point_mapping.py: maps points back through the image steps of the pipeline.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
export type Point = [number, number];
export type PointMapping = (p: Point) => Point;

export const identity: PointMapping = (p) => p;

/** Inverse of cropping at the top left corner (x, y). */
export const undoCrop = (x: number, y: number): PointMapping => (p) => [p[0] + x, p[1] + y];

/** Inverse of resizing an image from (w, h) before to (w, h) after. */
export function undoResize(wBefore: number, hBefore: number, wAfter: number, hAfter: number): PointMapping {
  const sx = wAfter / wBefore, sy = hAfter / hBefore;
  return (p) => [p[0] / sx, p[1] / sy];
}

/** Applies the mappings in the given order. */
export const chain = (...ms: PointMapping[]): PointMapping => (p) => ms.reduce((q, m) => m(q), p);
