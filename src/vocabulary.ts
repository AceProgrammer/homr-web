// Port of homr/transformer/vocabulary.py: the tokens of the transformer and the symbols it reads.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { Fraction } from './fraction';

export const nonote = '.';
export const empty = '_'; // decorations on a note, if there is no decoration
export const MULTIREST = 'rest_2m';

export const VALID_TIME_SIGNATURE_DENOMINATORS = [1, 2, 3, 4, 6, 8, 12, 16, 32, 48];
export const DYNAMICS = ['pppp', 'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'sfz', 'sffz', 'fp', 'sf', 'fz', 'rf', 'rfz', 'sfp', 'empty'];
export const DYNAMICS_MODIFIER = ['piu', 'dolce', 'poco', 'espress', 'subito', 'atempo', 'leggiero', 'pocopiu', 'sempre'];
export const OCTAVE_CLEFS = ['clef_G2_8vb', 'clef_G2_8va', 'clef_F4_8vb', 'clef_F4_8va'];
export const OCTAVE_SHIFTS = ['octaveShift_8va', 'octaveShift_8vb'];
export const OCTAVE_SHIFT_STOP = 'octaveShiftStop';

export function octavesOfClef(clef: string): number {
  if (clef.endsWith('_8vb')) return -1;
  if (clef.endsWith('_8va')) return 1;
  return 0;
}

export function octavesOfShift(shift: string): number {
  if (shift === 'octaveShift_8va') return 1;
  if (shift === 'octaveShift_8vb') return -1;
  return 0;
}

const isDigit = (c: string | undefined) => c !== undefined && c >= '0' && c <= '9';

export function transposeOctaves(pitch: string, octaves: number): string {
  if (octaves === 0 || pitch.length !== 2 || !isDigit(pitch[1])) return pitch;
  return pitch[0] + String(Number(pitch[1]) + octaves);
}

function buildDict(tokens: string[]): Map<string, number> {
  const result = new Map<string, number>();
  tokens.forEach((t, i) => {
    if (result.has(t)) throw new Error('Duplicated entry for ' + t);
    if (!t.trim() || t.trim() !== t || t.includes('&')) throw new Error('Invalid token ' + t);
    result.set(t, i);
  });
  return result;
}

const product = <A, B, C>(as: A[], bs: B[], cs: C[]): [A, B, C][] => as.flatMap((a) => bs.flatMap((b) => cs.map((c) => [a, b, c] as [A, B, C])));
const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i);

function buildRhythm(): Map<string, number> {
  const rhythm = ['PAD', 'BOS', 'EOS', 'chord'];
  rhythm.push('barline', 'doublebarline', 'bolddoublebarline');
  rhythm.push('repeatStart', 'repeatEnd', 'repeatEndStart');
  rhythm.push('voltaStart', 'voltaStop', 'voltaDiscontinue');
  rhythm.push(...range(3, 6).map((c) => `clef_F${c}`));
  rhythm.push(...range(1, 6).map((c) => `clef_C${c}`));
  rhythm.push(...range(1, 3).map((c) => `clef_G${c}`));
  rhythm.push('clef_TAB5');
  rhythm.push(...range(-7, 8).map((c) => `keySignature_${c}`));
  rhythm.push(...VALID_TIME_SIGNATURE_DENOMINATORS.map((c) => `timeSignature/${c}`));
  rhythm.push(...range(2, 11).map((c) => `rest_${c}m`));
  const kernBase = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 128];
  const kernValues = product(kernBase, ['', 'G'], ['', '.', '..']).map(([d, g, dot]) => `${d}${g}${dot}`);
  const irregular = [7, 11, 13, 18, 20, 21, 22, 24, 26, 28, 30, 34, 36, 40, 48, 56, 96];
  rhythm.push(...kernValues.map((d) => `note_${d}`), ...irregular.map((d) => `note_${d}`));
  rhythm.push(...kernValues.map((d) => `rest_${d}`), ...irregular.map((d) => `rest_${d}`));
  rhythm.push(...DYNAMICS.map((d) => `dynamic_${d}`));
  rhythm.push(...OCTAVE_CLEFS, ...OCTAVE_SHIFTS, OCTAVE_SHIFT_STOP);
  return buildDict(rhythm);
}

const buildLift = () => buildDict([nonote, empty, '#', '##', 'N', 'b', 'bb']);
const buildPosition = () => buildDict([nonote, 'upper', 'upper2', 'lower', 'lower2']);

export const isLowerPosition = (position: string) => position.startsWith('lower');
export const isUpperOrHasNoPosition = (position: string) => !isLowerPosition(position);

/** Splits combined articulations and keeps dynamic modifiers like dynamic_dolce in one piece. */
export function splitArticulations(articulation: string): string[] {
  const parts = articulation.split('_').filter((p) => p);
  const result: string[] = [];
  let i = 0;
  while (i < parts.length) {
    if (parts[i] === 'dynamic' && i + 1 < parts.length && DYNAMICS_MODIFIER.includes(parts[i + 1])) {
      result.push(`dynamic_${parts[i + 1]}`);
      i += 2;
    } else {
      result.push(parts[i]);
      i += 1;
    }
  }
  return result;
}

const ARTICULATIONS_LIEDER = [
  'accent', 'accent_accentStrong', 'accent_arpeggiate', 'accent_arpeggiate_fermata', 'accent_arpeggiate_staccato',
  'accent_arpeggiate_tenuto', 'accent_breathMark', 'accent_breathMark_fermata', 'accent_fermata', 'accent_fermata_tremolo',
  'accent_staccatissimo', 'accent_staccato', 'accent_staccato_tenuto', 'accent_staccato_tremolo', 'accent_staccato_trill',
  'accent_tenuto', 'accent_tremolo', 'accent_trill', 'accentStrong', 'accentStrong_arpeggiate', 'accentStrong_arpeggiate_fermata',
  'accentStrong_arpeggiate_staccato', 'accentStrong_arpeggiate_tenuto', 'accentStrong_breathMark', 'accentStrong_breathMark_fermata',
  'accentStrong_fermata', 'accentStrong_fermata_tremolo', 'accentStrong_staccatissimo', 'accentStrong_staccato',
  'accentStrong_staccato_tenuto', 'accentStrong_staccato_tremolo', 'accentStrong_staccato_trill', 'accentStrong_tenuto',
  'accentStrong_tremolo', 'accentStrong_trill', 'arpeggiate', 'arpeggiate_breathMark', 'arpeggiate_fermata',
  'arpeggiate_fermata_staccato', 'arpeggiate_fermata_tenuto', 'arpeggiate_staccatissimo', 'arpeggiate_staccatissimo_staccato',
  'arpeggiate_staccato', 'arpeggiate_staccato_tenuto', 'arpeggiate_tenuto', 'arpeggiate_tremolo', 'arpeggiate_trill',
  'breathMark', 'breathMark_fermata', 'breathMark_fermata_tenuto', 'breathMark_staccato', 'breathMark_tenuto',
  'breathMark_tremolo', 'breathMark_trill', 'fermata', 'fermata_staccato', 'fermata_tenuto', 'fermata_tremolo',
  'fermata_trill', 'fermata_turn', 'mordent', 'staccatissimo', 'staccatissimo_staccato', 'staccatissimo_staccato_tenuto',
  'staccatissimo_staccato_tenuto_trill', 'staccatissimo_tenuto', 'staccato', 'staccato_tenuto', 'staccato_tremolo',
  'staccato_trill', 'staccato_turn', 'tenuto', 'tenuto_tremolo', 'tenuto_trill', 'tremolo', 'trill', 'trill_turn', 'turn',
];

function buildArticulation(): Map<string, number> {
  return buildDict([
    nonote, empty, ...ARTICULATIONS_LIEDER, ...DYNAMICS_MODIFIER.map((d) => `dynamic_${d}`),
    'accent_accentStrong_tremolo', 'accent_arpeggiate_staccatissimo', 'accent_fermata_trill', 'fermata_mordent_staccato_trill',
    'fermata_staccatissimo', 'mordent_staccato', 'mordent_trill',
  ]);
}

export const SLURS = ['slurStart_slurStop', 'slurStart', 'slurStop'];
export const BEAMS = ['beamStart', 'beamContinue', 'beamStop'];

function buildSlur(): Map<string, number> {
  const slur = [nonote, empty, ...SLURS];
  for (const beam of BEAMS) slur.push(beam, ...SLURS.map((s) => `${beam}_${s}`));
  return buildDict(slur);
}

export function isBeamable(symbol: EncodedSymbol): boolean {
  return symbol.rhythm.startsWith('note') && symbol.getDuration().kern >= 8;
}

/** Splits the value of the slur branch, e.g. into ["slurStart", "beamStop"]. */
export function splitSlurAndBeam(value: string): [string, string] {
  if (value === nonote || value === empty) return [value, empty];
  const parts = value.split('_');
  const beams = parts.filter((p) => BEAMS.includes(p)), slurs = parts.filter((p) => !BEAMS.includes(p));
  return [slurs.join('_') || empty, beams.length ? beams[0] : empty];
}

function buildPitch(): Map<string, number> {
  const names = ['C', 'D', 'E', 'F', 'G', 'A', 'B'];
  const all = range(0, 10).flatMap((octave) => names.map((n) => `${n}${octave}`));
  return buildDict([nonote, empty, ...all.reverse()]);
}

export const hasRhythmSymbolAPosition = (rhythm: string) => ['note', 'rest', 'clef', 'dynamic', 'octaveShift'].some((p) => rhythm.startsWith(p));

export class Vocabulary {
  readonly rhythm = buildRhythm();
  readonly lift = buildLift();
  readonly articulation = buildArticulation();
  readonly pitch = buildPitch();
  readonly slur = buildSlur();
  readonly position = buildPosition();
}

export class SymbolDuration {
  readonly actualNotes: number;
  readonly normalNotes: number;
  readonly fraction: Fraction;
  constructor(readonly baseDuration: Fraction, readonly dots: number, actualNotes: number, normalNotes: number, readonly kern: number) {
    const an = new Fraction(actualNotes, normalNotes);
    this.actualNotes = an.n;
    this.normalNotes = an.d;
    let dur = baseDuration;
    let add = dur.div(2);
    for (let i = 0; i < dots; i++) { dur = dur.add(add); add = add.div(2); }
    if (this.actualNotes !== this.normalNotes) dur = dur.mul(new Fraction(this.normalNotes, this.actualNotes));
    this.fraction = dur;
  }
}

export function priorPowerOfTwo(n: number): number {
  if (n < 1) return 1;
  return 2 ** (31 - Math.clz32(n));
}

export function kernToSymbolDuration(kern: string): SymbolDuration {
  if (kern.endsWith('m')) return new SymbolDuration(new Fraction(1), 0, 1, 1, 4);
  let i = 0;
  while (i < kern.length && isDigit(kern[i])) i++;
  const baseStr = kern.slice(0, i), rest = kern.slice(i);
  const base = baseStr ? Number(baseStr) : 4;
  const dots = rest.split('.').length - 1;
  if (kern.includes('G')) return new SymbolDuration(new Fraction(0), dots, 1, 1, base);
  if (base === 0) return new SymbolDuration(new Fraction(1), dots, 1, 1, base);
  if ((base & (base - 1)) === 0) return new SymbolDuration(new Fraction(1, base), dots, 1, 1, base);
  const normal = priorPowerOfTwo(base);
  return new SymbolDuration(new Fraction(1, normal), dots, base, normal, normal);
}

const TUPLET = /^(note|rest)_(\d+)(.*)$/s;

/** A musical symbol split into the decoder's branches. */
export class EncodedSymbol {
  /** From the transformer's attention, in the staff image; imprecise. */
  coordinates: [number, number] | null;
  /** The coordinates mapped back to the image the user gave. */
  imageCoordinates: [number, number] | null = null;
  private duration: SymbolDuration | null = null;

  constructor(
    public rhythm: string,
    public pitch: string = nonote,
    public lift: string = nonote,
    public articulation: string = nonote,
    public slur: string = nonote,
    public position: string = nonote,
    coordinates: [number, number] | null = null,
  ) {
    this.coordinates = coordinates;
  }

  /** symbol._duration = None, after the rhythm changed */
  clearDuration(): void { this.duration = null; }

  /** copy.copy */
  clone(): EncodedSymbol {
    const r = new EncodedSymbol(this.rhythm, this.pitch, this.lift, this.articulation, this.slur, this.position, this.coordinates);
    r.imageCoordinates = this.imageCoordinates;
    r.duration = this.duration;
    return r;
  }

  isTuplet(): boolean { return this.removeTuplet().rhythm !== this.rhythm; }

  removeTuplet(): EncodedSymbol {
    // re.match only anchors at the start; (.*) without DOTALL stops at a newline, which tokens never hold
    const m = TUPLET.exec(this.rhythm);
    if (!m || m[3] === 'm') return this;
    let d = Number(m[2]);
    if (d % 3 === 0) d = Math.floor(d / 3) * 2;
    else if (d % 5 === 0) d = Math.floor(d / 5) * 4;
    else if (d % 7 === 0) d = Math.floor(d / 7) * 4;
    else return this;
    const r = this.clone();
    r.rhythm = m[1] + '_' + d + m[3];
    r.duration = null;
    return r;
  }

  changeLift(lift: string): EncodedSymbol { const r = this.clone(); r.lift = lift; return r; }

  toUpperPosition(): EncodedSymbol {
    if (isUpperOrHasNoPosition(this.position)) return this;
    const r = this.clone();
    r.position = this.position.replace('lower', 'upper');
    return r;
  }

  isValid(): boolean {
    const has = hasRhythmSymbolAPosition(this.rhythm);
    return [this.lift, this.articulation, this.pitch, this.slur, this.position].every((s) => (s !== nonote) === has);
  }

  addArticulations(articulations: string[]): EncodedSymbol {
    const all = [...articulations, ...splitArticulations(this.articulation)];
    const r = this.clone();
    r.articulation = pySorted(all).join('_');
    return r;
  }

  addSlurs(slurs: string[]): EncodedSymbol {
    const all = [...slurs, ...this.slur.split('_').filter((a) => a)];
    const r = this.clone();
    r.slur = pySorted(all).join('_');
    return r;
  }

  stripArticulations(toBeRemoved: string[], removeAll = false): [string[], EncodedSymbol] {
    if (this.articulation === nonote && !hasRhythmSymbolAPosition(this.rhythm)) return [[], this.clone()];
    const stripped: string[] = [], remaining: string[] = [];
    for (const a of splitArticulations(this.articulation)) (removeAll || toBeRemoved.includes(a) ? stripped : remaining).push(a);
    const r = this.clone();
    r.articulation = remaining.length ? remaining.join('_') : empty;
    return [stripped, r];
  }

  stripSlurs(toBeRemoved: string[], removeAll = false): [string[], EncodedSymbol] {
    if (this.slur === nonote && !hasRhythmSymbolAPosition(this.rhythm)) return [[], this.clone()];
    const stripped: string[] = [], remaining: string[] = [];
    for (const s of this.slur.split('_')) {
      if (!s) continue;
      (removeAll || toBeRemoved.includes(s) ? stripped : remaining).push(s);
    }
    const r = this.clone();
    r.slur = remaining.length ? remaining.join('_') : empty;
    return [stripped, r];
  }

  getDuration(): SymbolDuration {
    if (this.duration) return this.duration;
    if (!this.rhythm.startsWith('note') && !this.rhythm.startsWith('rest')) {
      console.warn('Warning, invalid symbol in group: Only notes and rests have durations');
      return new SymbolDuration(new Fraction(0), 0, 1, 1, 1);
    }
    const d = kernToSymbolDuration(this.rhythm.split('_')[1]);
    this.duration = d;
    return d;
  }

  toString(): string {
    return [this.rhythm, this.pitch, this.lift, this.articulation, this.slur, this.position].join(' ');
  }

  equals(o: unknown): boolean {
    return o instanceof EncodedSymbol && o.toString() === this.toString();
  }

  /** Python's __lt__: a < b when str(a) > str(b). */
  lessThan(o: EncodedSymbol): boolean { return this.toString() > o.toString(); }
}

/** Python's sorted() for strings (code point order). */
export function pySorted(a: string[]): string[] {
  return [...a].sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

/** Python's sorted() for symbols, using EncodedSymbol.__lt__. */
export function sortSymbols(a: EncodedSymbol[]): EncodedSymbol[] {
  return [...a].sort((x, y) => (x.lessThan(y) ? -1 : y.lessThan(x) ? 1 : 0));
}

const startsWithAny = (s: string, prefixes: string[]) => prefixes.some((p) => s.startsWith(p));

function removeRedundantClefsKeysAndTimeSignatures(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  let clefUpper = '', clefLower = '', key = '', time = '';
  return chords.map((chord) => {
    const result: EncodedSymbol[] = [];
    for (const s of chord) {
      if (s.rhythm.startsWith('clef')) {
        if (isUpperOrHasNoPosition(s.position)) {
          if (s.rhythm !== clefUpper) { clefUpper = s.rhythm; result.push(s); }
        } else if (s.rhythm !== clefLower) { clefLower = s.rhythm; result.push(s); }
      } else if (s.rhythm.startsWith('keySignature')) {
        if (s.rhythm !== key) { key = s.rhythm; result.push(s); }
      } else if (s.rhythm.startsWith('timeSignature')) {
        if (s.rhythm !== time) { time = s.rhythm; result.push(s); }
      } else result.push(s);
    }
    return result;
  });
}

function removeDuplicatedPitches(chord: EncodedSymbol[]): EncodedSymbol[] {
  if (chord.length <= 1 || !startsWithAny(chord[0].rhythm, ['note', 'rest'])) return chord;
  const byPitch = new Map<string, EncodedSymbol>();
  const order: string[] = [];
  for (const s of chord) {
    const key = s.pitch + ' ' + s.position;
    const seen = byPitch.get(key);
    if (seen) {
      // homr stores the longer note under the pitch alone, so it never replaces the first one
      if (s.getDuration().fraction.gt(seen.getDuration().fraction)) byPitch.set(s.pitch, s);
    } else {
      byPitch.set(key, s);
      order.push(key);
    }
  }
  return order.map((k) => byPitch.get(k)!);
}

function groupIntoChords(symbols: EncodedSymbol[]): EncodedSymbol[][] {
  const chords: EncodedSymbol[][] = [];
  let inChord = false;
  for (const s of symbols) {
    if (s.rhythm === 'chord') inChord = true;
    else if (inChord && chords.length > 0) { chords[chords.length - 1].push(s); inChord = false; }
    else chords.push([s]);
  }
  return chords;
}

function flattenChords(chords: EncodedSymbol[][]): EncodedSymbol[] {
  const result: EncodedSymbol[] = [];
  for (const chord of chords) {
    let inChord = false;
    for (const s of chord) {
      if (inChord) result.push(new EncodedSymbol('chord'));
      result.push(s);
      inChord = true;
    }
  }
  return result;
}

function groupIntoMeasures(chords: EncodedSymbol[][]): EncodedSymbol[][][] {
  const measures: EncodedSymbol[][][] = [];
  let current: EncodedSymbol[][] = [];
  for (const chord of chords) {
    current.push(chord);
    if (chord.length > 0 && (chord[0].rhythm.includes('barline') || chord[0].rhythm.includes('repeat'))) {
      measures.push(current);
      current = [];
    }
  }
  if (current.length > 0) measures.push(current);
  return measures;
}

function durationOfMeasure(measure: EncodedSymbol[][]): Fraction {
  let total = new Fraction(0);
  for (const chord of measure) {
    let d = new Fraction(0);
    for (const s of chord) {
      if (startsWithAny(s.rhythm, ['note', 'rest'])) {
        const f = s.getDuration().fraction;
        if (f.gt(0) && (f.lt(d) || d.eq(0))) d = f;
      }
    }
    total = total.add(d);
  }
  return total;
}

function typicalDurationOfMeasures(measures: EncodedSymbol[][][]): Fraction {
  const d = measures.map(durationOfMeasure);
  if (d.length === 0) return new Fraction(0);
  return [...d].sort((a, b) => a.cmp(b))[Math.floor(d.length / 2)];
}

/** The transformer tends to add too many tuplets; they are removed from measures that are too short. */
function fixOverEagerTuplets(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  const measures = groupIntoMeasures(chords);
  const mean = typicalDurationOfMeasures(measures);
  const result = measures.map((m) => (durationOfMeasure(m).lt(mean) ? m.map((c) => c.map((s) => s.removeTuplet())) : m));
  return result.flat();
}

/** Decided per staff line, as a voice can join single staffs and grand staffs. */
function onlyKeepLowerStaffIfThereIsAClef(chords: EncodedSymbol[][]): EncodedSymbol[][] {
  let hasLowerClef = false, lineStart = 0;
  return chords.map((chord, i) => {
    if (chord.some((s) => s.rhythm === 'newline')) { hasLowerClef = false; lineStart = i + 1; }
    const result: EncodedSymbol[] = [];
    for (const s of chord) {
      if (hasLowerClef) result.push(s);
      else if (i - lineStart < 5 && s.rhythm.startsWith('clef') && isLowerPosition(s.position)) { hasLowerClef = true; result.push(s); }
      else result.push(s.toUpperPosition());
    }
    return result;
  });
}

export function removeDuplicatedSymbols(symbols: EncodedSymbol[], cleanupTuplets = true): EncodedSymbol[] {
  let chords = groupIntoChords(symbols);
  if (cleanupTuplets) {
    chords = fixOverEagerTuplets(chords);
    chords = onlyKeepLowerStaffIfThereIsAClef(chords);
  }
  chords = chords.map(removeDuplicatedPitches);
  chords = removeRedundantClefsKeysAndTimeSignatures(chords);
  return flattenChords(chords);
}

export function sortTokenChords(symbols: EncodedSymbol[], keepChordSymbol = false): EncodedSymbol[][] {
  const chords: EncodedSymbol[][] = [];
  let inChord = false;
  for (const s of symbols) {
    if (s.rhythm === 'chord') inChord = true;
    else if (inChord && chords.length > 0) {
      if (keepChordSymbol) chords[chords.length - 1].push(new EncodedSymbol('chord'));
      chords[chords.length - 1].push(s);
      inChord = false;
    } else chords.push([s]);
  }
  return chords.map(sortSymbols);
}
