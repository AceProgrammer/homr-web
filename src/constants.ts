// Port of homr/constants.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
export const numberOfLinesOnAStaff = 5;
export const maxNumberOfLedgerLines = 4;
export const toleranceForStaffLineDetection = (u: number): number => u / 3;
export const maxLineGapSize = (u: number): number => 5 * u;
export const isShortLine = (u: number): number => u / 5;
export const isShortConnectedLine = (u: number): number => 2 * u;
export const barLineMaxWidth = (u: number): number => 2 * u;
export const barLineMinHeight = (u: number): number => 3 * u;
export const blackSpotRemovalThreshold = (u: number): number => 2 * u;
export const staffLineSegmentXTolerance = 10;
export const durationOfQuarter = 16;
export const imageNoiseLimit = 50;
export const staffPositionTolerance = 50;
export const maxAngleForLinesToBeParallel = 10;
export const NOTEHEAD_SIZE_RATIO = 1.285714;
