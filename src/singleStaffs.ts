// detect_single_staffs from homr/main.py: from the segmentation to the staffs with their notes and bar lines.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import type { Note, Staff } from './model';
import { type NoteheadWithStem, addBarLinesToStaffs, addNotesToStaffs, combineNoteheadsWithStems } from './noteDetection';
import * as np from './np';
import type { InputPredictions } from './segnet';
import { breakWideFragments, detectStaff, estimateUnitSizeFromClefs } from './staffDetection';
import { type PredictedSymbols, detectBarLines, predictSymbols } from './symbols';

export class NoStaffDetectedError extends Error {}

export interface SingleStaffs {
  staffs: Staff[];
  notes: Note[];
  symbols: PredictedSymbols;
  noteheadsWithStems: NoteheadWithStem[];
}

export function detectSingleStaffs(p: InputPredictions): SingleStaffs {
  const symbols = predictSymbols(p);
  symbols.staffFragments = breakWideFragments(symbols.staffFragments);
  const noteheadsWithStems = combineNoteheadsWithStems(symbols.noteheads, symbols.stemsRest);
  let headHeight: number;
  if (noteheadsWithStems.length) {
    headHeight = np.median(noteheadsWithStems.map((n) => n.notehead.size[1]));
  } else {
    const u = estimateUnitSizeFromClefs(symbols.staffFragments, symbols.clefsKeys);
    if (u === null) throw new NoStaffDetectedError('No noteheads or clefs found');
    headHeight = u;
  }
  const heads = noteheadsWithStems.map((n) => n.notehead);
  const stems = noteheadsWithStems.flatMap((n) => (n.stem ? [n.stem] : []));
  const barLinesOrRests = symbols.barLines.filter((l) => !l.isOverlappingWithAny(heads) && !l.isOverlappingWithAny(stems));
  const barLineBoxes = detectBarLines(barLinesOrRests, headHeight);
  const staffs = detectStaff(p.staff, symbols.staffFragments, symbols.clefsKeys, barLineBoxes, p.symbols);
  if (!staffs.length) throw new NoStaffDetectedError('No staffs found');
  addBarLinesToStaffs(staffs, barLineBoxes);
  const notes = addNotesToStaffs(staffs, noteheadsWithStems, p.notehead);
  return { staffs, notes, symbols, noteheadsWithStems };
}
