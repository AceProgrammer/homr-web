// homr's whole page reading (homr/main.py process_image, without the title): from a photo to MusicXML.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { type CV, type Image, useCv } from './image';
import { type TimeSignature, type XmlGeneratorArguments, generateXml, lastTimeSignatures, serialize } from './musicXml';
import { NumberReader } from './numberRecognition';
import { loadAndPreprocessPredictions } from './pipeline';
import type { OnnxModel } from './segnet';
import { detectSingleStaffs } from './singleStaffs';
import { parseStaffs, planStaffs } from './staffParsing';
import { groupStaffsWithModels } from './staffRelations';
import { repairSystemsOfPage } from './systemRepair';
import { Staff2Score, parseStaffTromr } from './transformer';
import type { EncodedSymbol } from './vocabulary';

export { NoStaffDetectedError } from './singleStaffs';

/** The six models of homr 1.0.0, loaded by the caller (onnxruntime-web). */
export interface HomrModels {
  segnet: OnnxModel;
  encoder: OnnxModel;
  decoder: OnnxModel;
  numbers: OnnxModel;
  pieces: OnnxModel;
  relations: OnnxModel;
}

export type HomrProgress =
  /** The note-finding model works through the page in tiles. */
  | { phase: 'segment'; done: number; total: number }
  /** Finding the staffs, notes and bar lines; quick. */
  | { phase: 'staffs' }
  /**
   * Reading the staffs, the longest part. staff counts from 0, in reading order; symbol is what was just read
   * (its position says the treble or bass staff of a grand staff), null when the staff is finished.
   */
  | { phase: 'read'; staff: number; staffs: number; step: number; symbol: EncodedSymbol | null }
  | { phase: 'write' };

export interface HomrResult {
  musicXml: string;
  voices: EncodedSymbol[][];
  /** The last time signature of each part, to pass on to the next page. */
  lastTimes: (TimeSignature | null)[];
}

export interface HomrOptions {
  xml?: XmlGeneratorArguments;
  /** The time signatures the previous page ended with, for a page that starts without one. */
  inheritedTimes?: (TimeSignature | null)[] | null;
  onProgress?: (p: HomrProgress) => void;
}

/** Reads one page of sheet music: a BGR photo in, MusicXML out. Throws NoStaffDetectedError when there is no music. */
export async function readSheetMusic(cv: CV, models: HomrModels, photo: Image, options: HomrOptions = {}): Promise<HomrResult> {
  const report = options.onProgress ?? (() => {});
  useCv(cv);
  const { predictions, toInputImage } = await loadAndPreprocessPredictions(cv, models.segnet, photo, (done, total) => report({ phase: 'segment', done, total }));
  report({ phase: 'staffs' });
  const { staffs } = detectSingleStaffs(predictions);
  const rows = repairSystemsOfPage(await groupStaffsWithModels(models.pieces, models.relations, predictions, staffs));
  const transformer = new Staff2Score(models.encoder, models.decoder);
  const total = planStaffs(rows).jobs.length;
  let staff = -1;
  const voices = await parseStaffs(rows, predictions.preprocessed, (image, s) => {
    staff++;
    const current = staff;
    return parseStaffTromr(transformer, image, s.isGrandstaff, (step, symbol) => report({ phase: 'read', staff: current, staffs: total, step, symbol }));
  }, new NumberReader(models.numbers), toInputImage);
  report({ phase: 'write' });
  const root = generateXml(options.xml ?? {}, voices, '', options.inheritedTimes ?? null);
  return { musicXml: `<?xml version='1.0' encoding='utf-8'?>\n${serialize(root)}`, voices, lastTimes: lastTimeSignatures(root) };
}
