// Port of homr/triplet_restoration.py: restores triplets which are printed without their "3".
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { Fraction } from './fraction';
import { type EncodedSymbol, sortTokenChords } from './vocabulary';

/** A note or rest of a measure: its voice, its duration and its index in the list of symbols. */
type Note = [string, Fraction, number];
type Measure = Note[][];
/** The indices of the notes of three chords in a row, and if the three start off the beat. */
type Three = [number[], boolean];
/** Keyed by the places of the chords and the note value; values hold sorted indices. */
type ThreesByPlace = Map<string, { places: number[]; value: string; indices: number[]; offBeat: boolean }>;

const MAX_THREES_IN_A_ROW = 4;
const MIN_TRIPLETS_ON_A_PAGE = 3;
const MAX_MEASURE_LENGTH = 2;
const PLAIN = /^(note|rest)_(4|8|16|32|64)$/;

const setKey = (indices: number[]) => indices.join(',');
const sortNum = (a: number[]) => [...a].sort((x, y) => x - y);
const union = (a: number[], b: number[]) => sortNum([...new Set([...a, ...b])]);
const intersects = (a: number[], b: number[] | Set<number>) => { const s = b instanceof Set ? b : new Set(b); return a.some((v) => s.has(v)); };

function asTriplet(symbol: EncodedSymbol): EncodedSymbol {
  const m = PLAIN.exec(symbol.rhythm);
  if (!m) return symbol;
  const r = symbol.clone();
  r.rhythm = `${m[1]}_${Math.floor((Number(m[2]) * 3) / 2)}`;
  r.clearDuration();
  return r;
}

function splitIntoMeasures(symbols: EncodedSymbol[]): Measure[] {
  const indexOf = new Map<EncodedSymbol, number>();
  symbols.forEach((s, i) => indexOf.set(s, i));
  const measures: Measure[] = [[]];
  for (const chord of sortTokenChords(symbols)) {
    const rhythm = chord[0].rhythm;
    if (rhythm.includes('barline') || rhythm.includes('repeat')) measures.push([]);
    else if ((rhythm.startsWith('note') || rhythm.startsWith('rest')) && !rhythm.endsWith('m')) {
      measures[measures.length - 1].push(chord
        .filter((s) => s.rhythm.startsWith('note') || s.rhythm.startsWith('rest'))
        .map((s): Note => [s.position, s.getDuration().fraction, indexOf.get(s)!]));
    }
  }
  return measures;
}

/** Times the measure as the MusicXML generator does; yields each chord's start and the voice and end of its notes. */
function* play(measure: Measure, triplets: Set<number> = new Set()): Generator<[Fraction, [string, Fraction][]]> {
  let clock = new Fraction(0, 1);
  let sounding: Fraction[] = [];
  for (const chord of measure) {
    const notes: [string, Fraction][] = [];
    for (const [voice, duration, index] of chord) {
      const played = triplets.has(index) ? duration.mul(2).div(3) : duration;
      if (played.gt(0)) notes.push([voice, clock.add(played)]);
    }
    yield [clock, notes];
    if (notes.length) {
      sounding.push(...notes.map(([, e]) => e));
      let next: Fraction | null = null;
      for (const e of sounding) if (e.gt(clock) && (next === null || e.lt(next))) next = e;
      clock = next!;
      sounding = sounding.filter((e) => e.gt(clock));
    }
  }
}

function countBreaks(measure: Measure, triplets: Set<number> = new Set()): [number, Fraction] {
  const endOfVoice = new Map<string, Fraction>();
  let breaks = 0;
  let size = new Fraction(0, 1);
  for (const [start, notes] of play(measure, triplets)) {
    const ends = new Map<string, Fraction>();
    for (const [voice, end] of notes) {
      const prev = ends.has(voice) ? ends.get(voice)! : end;
      ends.set(voice, prev.ge(end) ? prev : end); // max(a, b) keeps a on ties
    }
    for (const voice of ends.keys()) {
      if (endOfVoice.has(voice) && !endOfVoice.get(voice)!.eq(start)) {
        breaks++;
        const d = start.sub(endOfVoice.get(voice)!);
        size = size.add(d.lt(0) ? d.mul(-1) : d);
      }
    }
    for (const [v, e] of ends) endOfVoice.set(v, e);
  }
  if (endOfVoice.size) {
    let endOfMeasure: Fraction | null = null;
    for (const e of endOfVoice.values()) if (endOfMeasure === null || e.gt(endOfMeasure)) endOfMeasure = e;
    for (const e of endOfVoice.values()) {
      if (!e.eq(endOfMeasure!)) { breaks++; size = size.add(endOfMeasure!.sub(e)); }
    }
  }
  return [breaks, size];
}

function getLength(measure: Measure): Fraction {
  let max = new Fraction(0, 1), any = false;
  for (const [, notes] of play(measure)) for (const [, e] of notes) if (!any || e.gt(max)) { max = e; any = true; }
  return max;
}

function findSingleThrees(measure: Measure, symbols: EncodedSymbol[]): ThreesByPlace {
  const found: ThreesByPlace = new Map();
  const voices = [...new Set(measure.flatMap((c) => c.map(([v]) => v)))].sort();
  for (const voice of voices) {
    const chords = measure.map((chord, place): [number, number[]] => [place, chord.filter(([v]) => v === voice).map(([, , i]) => i)])
      .filter(([, notes]) => notes.length);
    const values: (string | null)[] = chords.map(([, notes]) => {
      const matches = notes.map((i) => PLAIN.exec(symbols[i].rhythm));
      const plain = new Set(matches.filter((m): m is RegExpExecArray => m !== null).map((m) => m[2]));
      return matches.every((m) => m !== null) && plain.size === 1 ? [...plain][0] : null;
    });
    let startOfRun = 0;
    values.forEach((value, i) => {
      if (i > 0 && (value === null || value !== values[i - 1])) startOfRun = i;
      if (value === null) return;
      const next3 = values.slice(i, i + 3);
      if (next3.length !== 3 || !next3.every((v) => v === value)) return;
      const inVoice = chords.slice(i, i + 3).flatMap(([, notes]) => notes);
      if (!inVoice.some((idx) => symbols[idx].rhythm.startsWith('note'))) return;
      const places = chords.slice(i, i + 3).map(([p]) => p);
      const key = `${places.join(',')}|${value}`;
      const prev = found.get(key);
      const offBeat = (i - startOfRun) % 3 !== 0;
      if (prev) { prev.indices = union(prev.indices, inVoice); prev.offBeat = prev.offBeat || offBeat; }
      else found.set(key, { places, value, indices: sortNum([...new Set(inVoice)]), offBeat });
    });
  }
  return found;
}

function addFollowingThree(inARow: ThreesByPlace, single: ThreesByPlace, measure: Measure, symbols: EncodedSymbol[]): ThreesByPlace {
  const longer: ThreesByPlace = new Map();
  for (const { places, value, indices, offBeat } of inARow.values()) {
    const voices = new Set(indices.map((i) => symbols[i].position));
    let nextPlace: number | null = null;
    for (let place = places[places.length - 1] + 1; place < measure.length; place++) {
      if (measure[place].some(([v]) => voices.has(v))) { nextPlace = place; break; }
    }
    for (const n of single.values()) {
      const nextVoices = new Set(n.indices.map((i) => symbols[i].position));
      if (n.value === value && n.places[0] === nextPlace && !intersects(indices, n.indices)
        && nextVoices.size === voices.size && [...nextVoices].every((v) => voices.has(v))) {
        const p = [...places, ...n.places];
        longer.set(`${p.join(',')}|${value}`, { places: p, value, indices: union(indices, n.indices), offBeat });
      }
    }
  }
  return longer;
}

function lexCmp(a: number[], b: number[]): number {
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] - b[i];
  return a.length - b.length;
}

function findThrees(measure: Measure, symbols: EncodedSymbol[]): Three[] {
  const single = findSingleThrees(measure, symbols);
  // dict(single.values()): keyed by the set of indices, first insertion keeps its place, last value wins
  const threes = new Map<string, Three>();
  for (const t of single.values()) {
    const k = setKey(t.indices);
    const prev = threes.get(k);
    if (prev) prev[1] = t.offBeat; else threes.set(k, [t.indices, t.offBeat]);
  }
  let inARow = single;
  for (let n = 0; n < MAX_THREES_IN_A_ROW - 1; n++) {
    inARow = addFollowingThree(inARow, single, measure, symbols);
    for (const t of inARow.values()) { const k = setKey(t.indices); if (!threes.has(k)) threes.set(k, [t.indices, t.offBeat]); }
  }
  return [...threes.values()].sort((a, b) => lexCmp(a[0], b[0]));
}

function chooseTriplets(measure: Measure, symbols: EncodedSymbol[]): number[][] {
  const chosen: number[][] = [];
  let triplets = new Set<number>();
  let breaks = countBreaks(measure);
  if (breaks[0] === 0 || getLength(measure).gt(MAX_MEASURE_LENGTH)) return [];
  const threes = findThrees(measure, symbols);
  for (;;) {
    let best: { b: [number, Fraction]; offBeat: boolean; indices: number[] } | null = null;
    for (const [indices, offBeat] of threes) {
      if (intersects(indices, triplets)) continue;
      const b = countBreaks(measure, new Set([...triplets, ...indices]));
      if (best === null) { best = { b, offBeat, indices }; continue; }
      // min by (breaks, size, off beat, sorted indices); the first of equals wins
      const c = b[0] - best.b[0] || b[1].cmp(best.b[1]) || Number(offBeat) - Number(best.offBeat) || lexCmp(indices, best.indices);
      if (c < 0) best = { b, offBeat, indices };
    }
    if (!best) break;
    if (best.b[0] >= breaks[0]) break;
    chosen.push(best.indices);
    triplets = new Set([...triplets, ...best.indices]);
    breaks = best.b;
  }
  return chosen;
}

const noteValue = (symbols: EncodedSymbol[], indices: number[]) => symbols[Math.min(...indices)].rhythm.split('_')[1];

/** Takes the symbols of one voice of a page and returns them with the unmarked triplets restored. */
export function restoreUnmarkedTriplets(symbols: EncodedSymbol[]): EncodedSymbol[] {
  const chosen = splitIntoMeasures(symbols).map((m) => chooseTriplets(m, symbols));
  const shown = new Map<string, number>();
  for (const inMeasure of chosen) for (const t of inMeasure) { const v = noteValue(symbols, t); shown.set(v, (shown.get(v) ?? 0) + 1); }
  const triplets = new Set<number>();
  for (const inMeasure of chosen) for (const t of inMeasure) if ((shown.get(noteValue(symbols, t)) ?? 0) >= MIN_TRIPLETS_ON_A_PAGE) for (const i of t) triplets.add(i);
  return symbols.map((s, i) => (triplets.has(i) ? asTriplet(s) : s));
}
