// Port of homr/music_xml_generator.py and homr/music_xml (tokens, model, mapping, builder, passes,
// accidentals, tuplets, writer): turns the voices of a page into MusicXML.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import { Fraction } from './fraction';
import { pyRound } from './image';
import {
  type EncodedSymbol, OCTAVE_SHIFT_STOP, empty, isLowerPosition, nonote, octavesOfClef, octavesOfShift,
  sortTokenChords, splitSlurAndBeam, transposeOctaves,
} from './vocabulary';

const durationOfQuarter = 16;

// ---------------------------------------------------------------- fractions

const truncF = (f: Fraction): number => Math.trunc(f.n / f.d) === f.n / f.d ? f.n / f.d : (f.n < 0 ? -Math.floor(-f.n / f.d) : Math.floor(f.n / f.d));
/** round(Fraction): to the nearest integer, ties to even. */
function roundF(f: Fraction): number {
  const fl = Math.floor(f.n / f.d);
  const rest = f.sub(fl);
  const c = rest.cmp(new Fraction(1, 2));
  if (c < 0) return fl;
  if (c > 0) return fl + 1;
  return fl % 2 === 0 ? fl : fl + 1;
}
const gcd = (a: number, b: number): number => { while (b) [a, b] = [b, a % b]; return Math.abs(a); };
const lcm = (values: number[]): number => values.reduce((a, b) => (a === 0 || b === 0 ? 0 : Math.abs(a * b) / gcd(a, b)), 1);
const maxF = (values: Fraction[], start: Fraction): Fraction => values.reduce((a, b) => (b.gt(a) ? b : a), start);
/** np.median of Fractions: exact, the mean of the two middle values for an even count. */
function medianF(values: Fraction[]): Fraction {
  const s = [...values].sort((a, b) => a.cmp(b));
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : s[m - 1].add(s[m]).div(2);
}

// ---------------------------------------------------------------- model

export interface Pitch { step: string; octave: string; alter: number | null }
const pitchKey = (p: Pitch) => `${p.step}|${p.alter === null ? '' : p.alter}|${p.octave}`;
interface Slur { type: string; number: number | null }

export class Note {
  pitch: Pitch | null = null;
  isChord = false;
  isGrace = false;
  isMeasureRest = false;
  duration: number | null = null;
  type: string | null = null;
  dots = 0;
  accidental: string | null = null;
  timeModification: [number, number] | null = null;
  position: string | null = null;
  beamState: string | null = null;
  beams: [number, string][] = [];
  stem: string | null = null;
  hasTremolo = false;
  ties: string[] = [];
  direct: string[] = [];
  tuplets: string[] = [];
  articulations: string[] = [];
  ornaments: [string, Record<string, string>, string | null][] = [];
  slurs: Slur[] = [];
  imagePosition: [number, number] | null = null;
  start = 0;
  constructor(public staff: number, public voice: number) {}
  get end(): number { return this.start + (this.duration ?? 0); }
  get isRest(): boolean { return this.pitch === null; }
  get isSecondVoice(): boolean { return (this.position ?? '').endsWith('2'); }
}

class Clef { readonly kind = 'clef'; constructor(public staff: number, public sign: string, public line: string, public octaveChange: number, public time = 0) {} }
class Key { readonly kind = 'key'; constructor(public fifths: number, public staff: number | null = null, public time = 0) {} }
class Time { readonly kind = 'time'; constructor(public beats: string, public beatType: string, public time = 0) {} }
class MultipleRest { readonly kind = 'multipleRest'; constructor(public measures: number, public time = 0) {} }
class Dynamics { readonly kind = 'dynamics'; constructor(public staff: number, public marks: [string, string | null][], public time = 0) {} }
class OctaveShift { readonly kind = 'octaveShift'; constructor(public staff: number, public type: string, public placement: string, public time = 0) {} }
export class Metronome { readonly kind = 'metronome'; constructor(public perMinute: number, public tempo: number, public time = 0) {} }
class NewSystem { readonly kind = 'newSystem'; constructor(public time = 0) {} }
class BarStyle { readonly kind = 'barStyle'; constructor(public style: string) {} }
class Ending { readonly kind = 'ending'; constructor(public type: string, public number: number) {} }
class Repeat { readonly kind = 'repeat'; constructor(public direction: string) {} }
class Barline { readonly kind = 'barline'; children: (BarStyle | Ending | Repeat)[] = []; constructor(public location: string, public time = 0) {} }

type Attribute = Clef | Key | Time | MultipleRest;
type Item = Note | Attribute | Dynamics | OctaveShift | Metronome | NewSystem | Barline;
const isAttribute = (i: Item): i is Attribute => i instanceof Clef || i instanceof Key || i instanceof Time || i instanceof MultipleRest;

class Measure {
  items: Item[] = [];
  constructor(public number: number, public isRestFiller = false) {}
  notes(): Note[] { return this.items.filter((i): i is Note => i instanceof Note); }
  hasNotes(): boolean { return this.items.some((i) => i instanceof Note); }
  chords(): Note[][] {
    const result: Note[][] = [];
    for (const n of this.notes()) {
      if (n.isChord && result.length) result[result.length - 1].push(n);
      else result.push([n]);
    }
    return result;
  }
  end(): number { return this.notes().reduce((a, n) => Math.max(a, n.end), 0); }
  barline(location: string): Barline {
    for (const i of this.items) if (i instanceof Barline && i.location === location) return i;
    const b = new Barline(location);
    this.items.push(b);
    return b;
  }
}

class Part {
  measures: Measure[] = [];
  divisions = 0;
  constructor(public id: string, public hasTwoStaves: boolean) {}
}

// ---------------------------------------------------------------- mapping

const ARTICULATIONS: Record<string, [string, string]> = {
  fermata: ['', 'fermata'], arpeggiate: ['', 'arpeggiate'], accent: ['articulations', 'accent'],
  accentStrong: ['articulations', 'strong-accent'], mordent: ['articulations', 'mordent'], staccato: ['articulations', 'staccato'],
  staccatissimo: ['articulations', 'staccatissimo'], tenuto: ['articulations', 'tenuto'], breathMark: ['articulations', 'breath-mark'],
  caesura: ['articulations', 'caesura'], doit: ['articulations', 'doit'], trill: ['ornaments', 'trill-mark'],
  turn: ['ornaments', 'inverted-turn'], tremolo: ['ornaments', 'tremolo'],
};
const BEAMS: Record<string, string> = { beamStart: 'begin', beamContinue: 'continue', beamStop: 'end' };
const BEAMS_PER_TYPE: Record<string, number> = { eighth: 1, '16th': 2, '32nd': 3, '64th': 4, '128th': 5 };
const DURATION_NAMES: Record<number, string> = { 0: 'breve', 1: 'whole', 2: 'half', 4: 'quarter', 8: 'eighth', 16: '16th', 32: '32nd', 64: '64th', 128: '128th' };
const LIFT_TO_ALTER: Record<string, number> = { N: 0, '#': 1, '##': 2, b: -1, bb: -2 };
const ALTER_TO_ACCIDENTAL: Record<number, string> = { [-1]: 'flat', 1: 'sharp', 2: 'double-sharp', [-2]: 'flat-flat', 0: 'natural' };
const BAR_STYLES: Record<string, string> = { bolddoublebarline: 'heavy-heavy', doublebarline: 'light-light' };

function durationName(kern: number): string {
  const name = DURATION_NAMES[kern];
  if (name === undefined) throw new Error(`No note type for duration ${kern}`); // a KeyError in homr
  return name;
}

// ---------------------------------------------------------------- tokens

export type TimeSignature = [string, string];

const isTimed = (s: EncodedSymbol) => s.rhythm.startsWith('note') || s.rhythm.startsWith('rest');
const lengthOf = (s: EncodedSymbol) => s.getDuration().fraction;

class SymbolChord {
  constructor(public symbols: EncodedSymbol[], public start: Fraction = new Fraction(0)) {}
  get rhythm(): string { return this.symbols.length ? this.symbols[0].rhythm : ''; }
  isBarline(): boolean { return this.rhythm.includes('barline') || this.rhythm.includes('repeat'); }
  isNotes(): boolean { return this.symbols.length > 0 && isTimed(this.symbols[0]) && !this.isMultiRest(); }
  isMultiRest(): boolean { return this.symbols.length === 1 && this.rhythm.startsWith('rest') && this.rhythm.endsWith('m'); }
  timed(): EncodedSymbol[] { return this.symbols.filter((s) => isTimed(s) && lengthOf(s).gt(0)); }
  intoPositions(): SymbolChord[] {
    const buckets = new Map<string, EncodedSymbol[]>();
    for (const s of this.symbols) { if (!buckets.has(s.position)) buckets.set(s.position, []); buckets.get(s.position)!.push(s); }
    const chords = [...buckets.values()].map((s) => new SymbolChord(s, this.start));
    // Voices of only rests go first (a stable sort)
    const allRests = (c: SymbolChord) => c.symbols.every((s) => s.rhythm.startsWith('rest'));
    return [...chords.filter(allRests), ...chords.filter((c) => !allRests(c))];
  }
}

function groupIntoChords(voice: EncodedSymbol[]): SymbolChord[] {
  const groups = splitMixedChords(sortTokenChords(voice).map((s) => new SymbolChord(s)));
  setStartTimes(groups);
  return groups;
}

function setStartTimes(groups: SymbolChord[]): void {
  let time = new Fraction(0);
  let sounding: Fraction[] = [];
  let voiceFree = new Map<string, Fraction>();
  for (const group of groups) {
    if (group.isBarline()) {
      group.start = time;
      time = new Fraction(0); sounding = []; voiceFree = new Map();
      continue;
    }
    const timed = group.isNotes() ? group.timed() : [];
    const free = maxF(timed.map((s) => voiceFree.get(s.position) ?? new Fraction(0)), new Fraction(0));
    if (free.gt(time)) time = free;
    sounding = sounding.filter((e) => e.gt(time));
    group.start = time;
    if (!timed.length) continue;
    // sorted(timed, key=length, reverse=True) keeps equal lengths in order
    const byLength = timed.map((s, i) => [s, i] as const).sort((a, b) => lengthOf(b[0]).cmp(lengthOf(a[0])) || a[1] - b[1]).map(([s]) => s);
    for (const s of byLength) voiceFree.set(s.position, time.add(lengthOf(s)));
    sounding.push(...timed.map((s) => time.add(lengthOf(s))));
    time = sounding.reduce((a, b) => (b.lt(a) ? b : a));
    sounding = sounding.filter((e) => e.gt(time));
  }
}

const BEFORE_NOTES_ORDER = ['clef', 'keySignature', 'timeSignature'];

function splitMixedChord(symbols: EncodedSymbol[]): EncodedSymbol[][] {
  const notes = symbols.filter(isTimed);
  if (!notes.length || notes.length === symbols.length) return [symbols];
  const others = symbols.filter((s) => !isTimed(s));
  const after = others.filter((s) => s.rhythm.includes('barline') || s.rhythm.includes('repeat'));
  const before = new Map<string, EncodedSymbol[]>();
  for (const s of others) {
    // `s not in after` compares by value
    if (after.some((a) => a.equals(s))) continue;
    const kind = s.rhythm.split('_')[0].split('/')[0];
    if (!before.has(kind)) before.set(kind, []);
    before.get(kind)!.push(s);
  }
  const rank = (k: string) => { const i = BEFORE_NOTES_ORDER.indexOf(k); return i < 0 ? BEFORE_NOTES_ORDER.length : i; };
  const ordered = [...before.keys()].map((k, i) => [k, i] as const).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(([k]) => k);
  return [...ordered.map((k) => before.get(k)!), notes, ...after.map((s) => [s])];
}

function splitMixedChords(groups: SymbolChord[]): SymbolChord[] {
  const result: SymbolChord[] = [];
  let splitBarline = false;
  for (const group of groups) {
    const parts = splitMixedChord(group.symbols);
    if (splitBarline && group.isBarline() && parts.length === 1) {
      if (group.rhythm === 'barline' && result[result.length - 1].rhythm !== 'barline') {
        splitBarline = false;
        continue;
      }
      result.pop();
    }
    result.push(...parts.map((p) => new SymbolChord(p)));
    splitBarline = parts.length > 1 && result[result.length - 1].isBarline();
  }
  return result;
}

function divisionAndMeasureLengths(groups: SymbolChord[]): [number, Fraction[], Fraction] {
  const lengths = [new Fraction(1, 4), ...groups.filter((g) => g.isNotes()).flatMap((g) => g.timed().map(lengthOf))];
  const division = lcm(lengths.map((d) => d.d));
  const segments: Fraction[][] = [[]];
  let leading: Fraction[] = [];
  let hasTimeSignature = false;
  let end = new Fraction(0);
  for (const group of groups) {
    if (group.rhythm.startsWith('timeSignature')) {
      if (end.gt(0)) { segments[segments.length - 1].push(end); end = new Fraction(0); }
      if (hasTimeSignature) segments.push([]);
      else leading = [...segments[0]];
      hasTimeSignature = true;
    } else if (group.isBarline()) {
      if (end.gt(0)) segments[segments.length - 1].push(end);
      end = new Fraction(0);
    } else if (group.isNotes()) {
      end = maxF(group.timed().map((s) => group.start.add(lengthOf(s))), end);
    }
  }
  if (end.gt(0)) segments[segments.length - 1].push(end);
  const all = segments.flat();
  if (!all.length) return [division, segments.map(() => new Fraction(1)), new Fraction(1)];
  const result: Fraction[] = [];
  let following = medianF(all);
  for (const segment of [...segments].reverse()) {
    if (segment.length) following = medianF(segment);
    result.push(following);
  }
  result.reverse();
  const leadingLength = leading.length ? medianF(leading) : result[0];
  return [division, result, leadingLength];
}

function timeSignatureOf(rhythm: string, measureLength: Fraction): [number, number] {
  const [numerator, denominatorText] = rhythm.slice('timeSignature'.length).split('/');
  const denominator = parseInt(denominatorText, 10);
  if (numerator) return [parseInt(numerator, 10), denominator];
  for (const candidate of [denominator, 2 * denominator, 4 * denominator]) {
    const beats = measureLength.mul(candidate);
    if (beats.d === 1 && candidate <= 16) return [Math.max(beats.n, 1), candidate];
  }
  return [Math.max(roundF(measureLength.mul(denominator)), 1), denominator];
}

function startsWithTimeSignature(groups: SymbolChord[]): boolean {
  for (const g of groups) {
    if (g.rhythm.startsWith('timeSignature')) return true;
    if (['note', 'rest', 'measureRest'].some((p) => g.rhythm.startsWith(p)) || g.isBarline()) return false;
  }
  return false;
}

function timeSignatureLength(time: TimeSignature | null): Fraction | null {
  if (!time) return null;
  const a = /^\s*[+-]?\d+\s*$/.test(time[0]) ? parseInt(time[0], 10) : NaN;
  const b = /^\s*[+-]?\d+\s*$/.test(time[1]) ? parseInt(time[1], 10) : NaN;
  if (Number.isNaN(a) || Number.isNaN(b) || b === 0) return null;
  const r = new Fraction(a, b);
  return r.gt(0) ? r : null;
}

// ---------------------------------------------------------------- builder

const getStaff = (s: EncodedSymbol) => (isLowerPosition(s.position) ? 2 : 1);
const getXmlVoice = (staff: number, layer: number) => (staff - 1) * 4 + layer + 1;

function kindOf(group: SymbolChord): string {
  const s = group.symbols[0];
  const r = s.rhythm;
  if (r.startsWith('note') || r.startsWith('rest')) return group.symbols.length === 1 && r.endsWith('m') ? 'multiRest' : 'notes';
  if (r === 'measureRest' || r === 'newline') return r;
  for (const p of ['clef', 'keySignature', 'timeSignature']) if (r.startsWith(p)) return p;
  if (group.isBarline()) return 'barline';
  if (['voltaStart', 'voltaStop', 'voltaDiscontinue'].some((p) => r.startsWith(p))) return 'volta';
  if (r.startsWith('dynamic') || r.startsWith('octaveShift') || s.articulation.startsWith('dynamic')) return 'marking';
  return 'unsupported';
}

const REPEATS: Record<string, [Repeat[] | null, Repeat[]]> = {
  repeatStart: [null, [new Repeat('forward')]],
  repeatEnd: [[new Repeat('backward')], []],
  repeatEndStart: [[new Repeat('backward')], [new Repeat('forward')]],
};
const barStyle = (rhythm: string): BarStyle[] => (rhythm === 'barline' ? [] : [new BarStyle(BAR_STYLES[rhythm] ?? 'light-light')]);
function addSigns(barline: Barline, signs: (Repeat | BarStyle)[]): void {
  for (const sign of signs) {
    if (sign instanceof Repeat && barline.children.some((c) => c instanceof Repeat)) continue;
    barline.children.push(sign instanceof Repeat ? new Repeat(sign.direction) : sign);
  }
}

function groupNotes(notes: EncodedSymbol[]): [Fraction, EncodedSymbol[]][] {
  const groups = new Map<string, [Fraction, EncodedSymbol[]]>();
  const maxDuration = maxF(notes.map((n) => n.getDuration().fraction), notes[0].getDuration().fraction);
  for (const note of notes) {
    let d = note.getDuration().fraction;
    if (note.rhythm.includes('G')) d = new Fraction(0);
    else if (d.n === 0) d = maxDuration;
    const k = d.toString();
    if (!groups.has(k)) groups.set(k, [d, []]);
    groups.get(k)![1].push(note);
  }
  return [...groups.values()].sort((a, b) => a[0].cmp(b[0]));
}

class PartBuilder {
  private groups: SymbolChord[];
  private division: number;
  private nominators: Fraction[];
  private leadingLength: Fraction;
  private nominator: Fraction;
  private inheritedTime: TimeSignature | null;
  private beats = 4 * durationOfQuarter;
  private timeSignatureNo = 0;
  private voltaNumber = 1;
  private lastVoltaMeasure = -10;
  private clefOctaves = new Map<number, number>();
  private shiftOctaves = new Map<number, number>();
  private time = 0;
  private restMeasures = 0;
  private measure = new Measure(1);

  constructor(voice: EncodedSymbol[], private part: Part, metronome: Metronome | null, inheritedTime: TimeSignature | null) {
    this.groups = groupIntoChords(voice);
    [this.division, this.nominators, this.leadingLength] = divisionAndMeasureLengths(this.groups);
    this.nominator = this.leadingLength;
    const inheritedLength = timeSignatureLength(inheritedTime);
    if (inheritedLength !== null && !startsWithTimeSignature(this.groups)) this.nominator = inheritedLength;
    else inheritedTime = null;
    this.inheritedTime = inheritedTime;
    part.divisions = Math.floor(this.division / 4);
    if (metronome) this.measure.items.push(metronome);
  }

  build(): Measure[] {
    this.groups.forEach((group, index) => {
      this.time = this.divisions(group.start, 0);
      switch (kindOf(group)) {
        case 'notes': this.onNotes(group); break;
        case 'multiRest': this.onMultiRest(group); break;
        case 'measureRest': this.onMeasureRest(group); break;
        case 'newline': this.onNewline(index); break;
        case 'clef': this.onClef(group); break;
        case 'keySignature': this.onKey(group); break;
        case 'timeSignature': this.onTime(group); break;
        case 'barline': this.onBarline(group); break;
        case 'volta': this.onVolta(group); break;
        case 'marking': this.onMarking(group); break;
        default: break; // not supported yet
      }
    });
    const measures = this.part.measures;
    if (this.measure.hasNotes() || !measures.length) {
      this.stopOctaveShifts(this.measure);
      this.closeMeasure();
    } else this.stopOctaveShifts(measures[measures.length - 1]);
    if (!measures[0].items.some((i) => i instanceof Time)) {
      if (this.inheritedTime) measures[0].items.push(new Time(this.inheritedTime[0], this.inheritedTime[1]));
      else {
        const [beats, beatType] = timeSignatureOf('timeSignature/4', this.leadingLength);
        measures[0].items.push(new Time(String(beats), String(beatType)));
      }
    }
    return measures;
  }

  private closeMeasure(): void {
    this.markWholeMeasureRests();
    this.part.measures.push(this.measure);
    let number = this.measure.number;
    for (let i = 0; i < this.restMeasures; i++) {
      number++;
      const filler = new Measure(number, true);
      this.addMeasureRests(filler);
      this.part.measures.push(filler);
    }
    this.restMeasures = 0;
    this.measure = new Measure(number + 1);
  }

  private closeOrReuseMeasure(): Measure | null {
    if (this.measure.hasNotes()) return this.measure;
    const ms = this.part.measures;
    return ms.length ? ms[ms.length - 1] : null;
  }

  private onNotes(group: SymbolChord): void {
    for (const chord of group.intoPositions()) this.measure.items.push(...this.noteChord(chord));
  }

  private onMultiRest(group: SymbolChord): void {
    if (this.measure.items.some((i) => i instanceof MultipleRest)) return;
    const duration = parseInt(group.symbols[0].rhythm.split('_')[1].replaceAll('m', ''), 10);
    this.measure.items.push(new MultipleRest(duration, this.time));
    if (duration > 0) {
      this.addMeasureRests(this.measure);
      this.restMeasures = duration - 1;
    }
  }

  private onMeasureRest(group: SymbolChord): void {
    const rests = group.symbols.map((s, i) => [s, i] as const).sort((a, b) => getStaff(a[0]) - getStaff(b[0]) || a[1] - b[1]);
    for (const [rest] of rests) this.measure.items.push(this.measureRest(getStaff(rest)));
  }

  private onNewline(index: number): void {
    this.stopOctaveShifts(this.measure);
    if (index !== this.groups.length - 1) this.measure.items.push(new NewSystem(this.time));
  }

  private onClef(group: SymbolChord): void {
    for (const clef of group.symbols) {
      if (!clef.rhythm.startsWith('clef')) continue;
      const signAndLine = clef.rhythm.split('_')[1];
      const octaves = octavesOfClef(clef.rhythm);
      const staff = getStaff(clef);
      this.measure.items.push(new Clef(staff, signAndLine[0], signAndLine[1], octaves, this.time));
      this.clefOctaves.set(staff, octaves);
    }
  }

  private onKey(group: SymbolChord): void {
    this.measure.items.push(new Key(parseInt(group.symbols[0].rhythm.split('_')[1], 10), null, this.time));
  }

  private onTime(group: SymbolChord): void {
    this.nominator = this.nominators[Math.min(this.timeSignatureNo, this.nominators.length - 1)];
    this.timeSignatureNo++;
    let denominator: number;
    [this.beats, denominator] = timeSignatureOf(group.symbols[0].rhythm, this.nominator);
    this.nominator = new Fraction(this.beats, denominator);
    this.measure.items.push(new Time(String(this.beats), String(denominator), this.time));
  }

  private onBarline(group: SymbolChord): void {
    const rhythm = group.rhythm;
    const [right, left] = REPEATS[rhythm] ?? [barStyle(rhythm), []];
    if (right !== null) {
      const isEmptyPickup = rhythm.includes('barline') && !this.part.measures.length;
      const ending = isEmptyPickup ? this.measure : this.closeOrReuseMeasure();
      if (ending && right.length) addSigns(ending.barline('right'), right);
      if (ending === this.measure) this.closeMeasure();
    } else if (this.measure.hasNotes()) this.closeMeasure();
    if (left.length) addSigns(this.measure.barline('left'), left);
  }

  private onVolta(group: SymbolChord): void {
    if (group.rhythm.startsWith('voltaStart')) {
      this.voltaNumber = this.measure.number === this.lastVoltaMeasure + 1 ? this.voltaNumber + 1 : 1;
      this.measure.barline('left').children.push(new Ending('start', this.voltaNumber));
      return;
    }
    const stopped = this.closeOrReuseMeasure();
    if (stopped) {
      this.lastVoltaMeasure = stopped.number;
      stopped.barline('right').children.push(new Ending(group.rhythm.startsWith('voltaStop') ? 'stop' : 'discontinue', this.voltaNumber));
    }
  }

  private onMarking(group: SymbolChord): void {
    for (const m of group.symbols) {
      if (m.rhythm.startsWith('octaveShift')) this.octaveShift(m);
      else this.dynamic(m);
    }
  }

  private divisions(duration: Fraction, minimum = 1): number {
    return Math.max(minimum, truncF(duration.mul(this.division)));
  }

  private measureRest(staff: number): Note {
    const n = new Note(staff, 1);
    n.isMeasureRest = true;
    n.duration = this.divisions(this.nominator);
    return n;
  }

  private markWholeMeasureRests(): void {
    const staffs = [...new Set(this.measure.notes().map((n) => n.staff))];
    for (const staff of staffs) {
      const notes = this.measure.notes().filter((n) => n.staff === staff && !n.isGrace);
      if (notes.length !== 1) continue;
      const rest = notes[0];
      if (rest.isRest && rest.type === 'whole' && rest.dots === 0 && rest.timeModification === null) {
        rest.isMeasureRest = true;
        rest.start = 0;
        rest.duration = this.divisions(this.nominator);
      }
    }
  }

  private addMeasureRests(measure: Measure): void {
    for (const staff of this.part.hasTwoStaves ? [1, 2] : [1]) measure.items.push(this.measureRest(staff));
  }

  private dynamic(s: EncodedSymbol): void {
    const marks: [string, string | null][] = [];
    if (s.rhythm.startsWith('dynamic')) {
      const name = s.rhythm.slice(s.rhythm.indexOf('_') + 1);
      if (s.rhythm.includes('_') && name !== 'empty') marks.push([name, null]);
    }
    if (s.articulation.startsWith('dynamic')) {
      const i = s.articulation.indexOf('_');
      marks.push(['other-dynamics', s.articulation.slice(i + 1).replaceAll('piu', 'più')]);
    }
    if (marks.length) this.measure.items.push(new Dynamics(getStaff(s), marks, this.time));
  }

  private octaveShift(s: EncodedSymbol): void {
    const staff = getStaff(s);
    if ((this.shiftOctaves.get(staff) ?? 0) !== 0) {
      this.measure.items.push(new OctaveShift(staff, 'stop', 'above', this.time));
      this.shiftOctaves.set(staff, 0);
    }
    if (s.rhythm === OCTAVE_SHIFT_STOP) return;
    const octaves = octavesOfShift(s.rhythm);
    if (octaves === 0) return;
    const [type, placement] = octaves > 0 ? ['down', 'above'] : ['up', 'below'];
    this.measure.items.push(new OctaveShift(staff, type, placement, this.time));
    this.shiftOctaves.set(staff, octaves);
  }

  private stopOctaveShifts(measure: Measure): void {
    for (const [staff, octaves] of this.shiftOctaves) {
      if (octaves !== 0) measure.items.push(new OctaveShift(staff, 'stop', 'above', measure.end()));
    }
    this.shiftOctaves = new Map();
  }

  private noteChord(chord: SymbolChord): Note[] {
    const start = this.divisions(chord.start, 0);
    const result: Note[] = [];
    groupNotes(chord.symbols).forEach(([layerDuration, symbols], layer) => {
      const notes = symbols.filter((n) => n.pitch !== empty && n.pitch !== nonote);
      const rests = symbols.filter((n) => n.pitch === empty || n.pitch === nonote);
      notes.forEach((n, i) => result.push(this.note(n, layer, i > 0, start)));
      if (rests.length && layerDuration.gt(0)) result.push(this.note(rests[0], layer, false, start));
    });
    return result;
  }

  private note(s: EncodedSymbol, layer: number, isChord: boolean, start: number): Note {
    const staff = getStaff(s);
    const duration = s.getDuration();
    const note = new Note(staff, getXmlVoice(staff, layer));
    note.isChord = isChord;
    note.start = start;
    note.isGrace = s.rhythm.includes('G');
    note.position = s.position;
    if (s.pitch === empty) note.isMeasureRest = duration.fraction.n === 0;
    else if (s.pitch !== nonote) {
      const octaves = (this.clefOctaves.get(staff) ?? 0) + (this.shiftOctaves.get(staff) ?? 0);
      const sounding = transposeOctaves(s.pitch, octaves);
      note.pitch = { step: sounding[0], octave: sounding.slice(1), alter: null };
      if (s.lift !== nonote && s.lift !== empty) {
        if (!(s.lift in LIFT_TO_ALTER)) throw new Error(`Unknown lift ${s.lift}`);
        note.pitch.alter = LIFT_TO_ALTER[s.lift];
      }
    }
    if (note.isGrace) note.type = durationName(duration.kern);
    else if (duration.fraction.n > 0) {
      note.duration = Math.max(1, truncF(duration.fraction.mul(this.division)));
      note.type = durationName(duration.kern === 0 ? 1 : duration.kern);
    } else {
      note.duration = this.beats;
      note.type = DURATION_NAMES[0];
    }
    note.dots = duration.dots;
    if (duration.actualNotes !== duration.normalNotes) note.timeModification = [duration.actualNotes, duration.normalNotes];
    const [slurs, beam] = splitSlurAndBeam(s.slur);
    if (beam in BEAMS && note.pitch !== null) note.beamState = BEAMS[beam];
    this.addArticulations(note, s.articulation);
    addSlurs(note, slurs, staff);
    if (s.imageCoordinates) note.imagePosition = [pyRound(s.imageCoordinates[0]), pyRound(s.imageCoordinates[1])];
    return note;
  }

  private addArticulations(note: Note, articulations: string): void {
    if (articulations.startsWith('dynamic')) return;
    for (const a of articulations.split('_')) {
      if (a === '' || a === nonote) continue;
      const m = ARTICULATIONS[a];
      if (!m) throw new Error(`Unsupported articulation ${a}`);
      const [container, tag] = m;
      if (container === '') note.direct.push(tag);
      else if (container === 'articulations') note.articulations.push(tag);
      else if (a === 'tremolo') note.hasTremolo = true;
      else note.ornaments.push([tag, {}, null]);
    }
  }
}

function addSlurs(note: Note, slurs: string, number: number): void {
  if (slurs === nonote || slurs === '_' || slurs === '') return;
  const types: Record<string, string[]> = { slurStart: ['start'], slurStop: ['stop'], slurStart_slurStop: ['stop', 'start'] };
  if (!types[slurs]) throw new Error(`Unsupported slur ${slurs}`);
  note.slurs.push(...types[slurs].map((t) => ({ type: t, number })));
}

// ---------------------------------------------------------------- passes

function rebalanceVoices(part: Part): void {
  for (const measure of part.measures) if (!measure.isRestFiller) rebalanceMeasure(measure);
}

const sameEvent = (a: Note, b: Note) => a.staff === b.staff && a.start === b.start && a.end === b.end;

function rebalanceMeasure(measure: Measure): void {
  const events: Note[][] = [];
  for (const note of measure.notes()) {
    const last = events.length ? events[events.length - 1][0] : null;
    if (note.isChord && last && sameEvent(last, note)) events[events.length - 1].push(note);
    else events.push([note]);
  }
  const byStaff = new Map<number, Note[][]>();
  for (const e of events) { if (!byStaff.has(e[0].staff)) byStaff.set(e[0].staff, []); byStaff.get(e[0].staff)!.push(e); }
  for (const [staff, staffEvents] of byStaff) {
    let active: [number, number][] = [];
    const sorted = staffEvents.map((e, i) => [e, i] as const).sort((a, b) => a[0][0].start - b[0][0].start || a[0][0].end - b[0][0].end || a[1] - b[1]).map(([e]) => e);
    for (const event of sorted) {
      const first = event[0];
      active = active.filter(([end]) => end > first.start);
      const used = new Set(active.map(([, v]) => v));
      let voice = first.isSecondVoice ? 2 : 1;
      if (used.has(voice)) { for (let v = 1; v < used.size + 2; v++) if (!used.has(v)) { voice = v; break; } }
      active.push([first.end, voice]);
      for (const n of event) n.voice = getXmlVoice(staff, voice - 1);
    }
  }
}

const findSlur = (n: Note, type: string) => n.slurs.find((s) => s.type === type) ?? null;

function convertTies(part: Part): void {
  const previous = new Map<string, Note[]>();
  for (const measure of part.measures) {
    for (const event of measure.chords()) {
      const key = `${event[0].staff},${event[0].voice}`;
      const before = previous.get(key);
      previous.set(key, event);
      if (before) tieEvent(before, event);
    }
  }
}

function tieEvent(before: Note[], after: Note[]): void {
  let isTied = false;
  for (const startNote of before) {
    const begin = findSlur(startNote, 'start');
    if (!begin || !startNote.pitch) continue;
    for (const stopNote of after) {
      if (!stopNote.pitch || pitchKey(stopNote.pitch) !== pitchKey(startNote.pitch)) continue;
      const end = findSlur(stopNote, 'stop');
      if (!end) continue;
      // list.remove: the first slur equal by value
      startNote.slurs.splice(startNote.slurs.findIndex((s) => s.type === begin.type && s.number === begin.number), 1);
      stopNote.slurs.splice(stopNote.slurs.findIndex((s) => s.type === end.type && s.number === end.number), 1);
      startNote.ties.unshift('start');
      stopNote.ties.unshift('stop');
      isTied = true;
      break;
    }
  }
  if (isTied && before.length > 1 && after.length > 1) {
    const afterByPitch = new Map<string, Note>();
    for (const n of after) if (n.pitch) afterByPitch.set(pitchKey(n.pitch), n);
    for (const startNote of before) {
      if (!startNote.pitch) continue;
      const held = afterByPitch.get(pitchKey(startNote.pitch));
      if (!held || startNote.ties.includes('start') || held.ties.includes('stop')) continue;
      startNote.ties.unshift('start');
      held.ties.unshift('stop');
    }
  }
}

function keySignatureAlters(fifths: number): Map<string, number> {
  if (fifths > 0) return new Map([...'FCGDAEB'.slice(0, fifths)].map((s) => [s, 1]));
  if (fifths < 0) return new Map([...'BEADGCF'.slice(0, -fifths)].map((s) => [s, -1]));
  return new Map();
}

function addAccidentals(part: Part): void {
  let keyAlters = new Map<string, number>();
  for (const measure of part.measures) {
    for (const item of measure.items) if (item instanceof Key) keyAlters = keySignatureAlters(item.fifths);
    addMeasureAccidentals(measure, keyAlters);
  }
}

function addMeasureAccidentals(measure: Measure, keyAlters: Map<string, number>): void {
  const newLine = measure.items.some((i) => i instanceof NewSystem);
  const active = new Map<string, number>();
  const printed = new Set<string>();
  const notes = measure.notes().map((n, i) => [n, i] as const)
    .sort((a, b) => a[0].start - b[0].start || Number(!a[0].isGrace) - Number(!b[0].isGrace) || a[1] - b[1]).map(([n]) => n);
  for (const note of notes) {
    if (!note.pitch || (note.ties.includes('stop') && !(newLine && note.start === 0))) continue;
    const step = note.pitch.step;
    const pk = `${note.staff}|${step}|${note.pitch.octave}`;
    const alter = Math.trunc(note.pitch.alter ?? 0);
    const current = active.has(pk) ? active.get(pk)! : (keyAlters.get(step) ?? 0);
    if (alter !== current) {
      const unison = `${note.start}#${pk}#${alter}`;
      if (note.isGrace || !printed.has(unison)) {
        note.accidental = ALTER_TO_ACCIDENTAL[alter];
        if (!note.isGrace) printed.add(unison);
      }
    }
    active.set(pk, alter);
  }
}

function addStems(part: Part): void {
  for (const measure of part.measures) {
    const notes = measure.notes().filter((n) => !n.isRest);
    for (const staff of new Set(notes.map((n) => n.staff))) {
      const onStaff = notes.filter((n) => n.staff === staff);
      if (new Set(onStaff.filter((n) => n.position).map((n) => n.isSecondVoice)).size < 2) continue;
      for (const n of onStaff) n.stem = n.isSecondVoice ? 'down' : 'up';
    }
  }
}

interface BeamEvent { notes: Note[]; isGrace: boolean; state: string | null; start: [number, number]; end: [number, number] }
const beamPosition = (e: BeamEvent) => e.notes[0].position ?? '';
const beamStaff = (e: BeamEvent) => e.notes[0].staff;
const beamCount = (n: Note) => BEAMS_PER_TYPE[n.type ?? ''] ?? 0;
const tupleCmp = (a: [number, number], b: [number, number]) => a[0] - b[0] || a[1] - b[1];

function convertBeams(part: Part): void {
  const openGroups = new Map<string, { position: string; isGrace: boolean; events: BeamEvent[] }>();
  const groups: BeamEvent[][] = [];
  const close = (key: string) => {
    const g = openGroups.get(key);
    openGroups.delete(key);
    if (g && g.events.length >= 2) groups.push(g.events);
  };
  for (const event of beamEvents(part)) {
    const key = `${beamPosition(event)}|${event.isGrace}`;
    if (event.state === null || beamCount(event.notes[0]) === 0) { close(key); continue; }
    if (event.state === 'begin') close(key);
    else if (!openGroups.has(key)) {
      const other = crossStaffGroup(openGroups, event);
      if (other !== null) {
        openGroups.get(other)!.events.push(event);
        if (event.state === 'end') close(other);
        continue;
      }
    }
    if (!openGroups.has(key)) openGroups.set(key, { position: beamPosition(event), isGrace: event.isGrace, events: [] });
    openGroups.get(key)!.events.push(event);
    if (event.state === 'end') close(key);
  }
  for (const key of [...openGroups.keys()]) close(key);
  for (const group of groups) {
    joinVoice(group);
    writeBeams(group.map((e) => e.notes[0]));
  }
}

function joinVoice(group: BeamEvent[]): void {
  const staves = new Map<number, number>();
  for (const e of group) staves.set(beamStaff(e), (staves.get(beamStaff(e)) ?? 0) + 1);
  let main = -1;
  for (const [staff, count] of staves) if (main < 0 || count > staves.get(main)! || (count === staves.get(main)! && staff > main)) main = staff;
  const voice = group.find((e) => beamStaff(e) === main)!.notes[0].voice;
  for (const e of group) for (const n of e.notes) n.voice = voice;
}

function beamEvents(part: Part): BeamEvent[] {
  const events: BeamEvent[] = [];
  part.measures.forEach((measure, measureNo) => {
    for (const chord of measure.chords()) {
      const first = chord[0];
      const state = chord.find((n) => n.beamState)?.beamState ?? null;
      if (first.position === null || first.isRest) continue;
      events.push({ notes: chord, isGrace: first.isGrace, state, start: [measureNo, first.start], end: [measureNo, first.end] });
    }
  });
  return events.map((e, i) => [e, i] as const).sort((a, b) => tupleCmp(a[0].start, b[0].start) || a[1] - b[1]).map(([e]) => e);
}

function crossStaffGroup(openGroups: Map<string, { position: string; isGrace: boolean; events: BeamEvent[] }>, event: BeamEvent): string | null {
  const candidates = [...openGroups.entries()].filter(([, g]) => g.isGrace === event.isGrace
    && beamStaff(g.events[0]) !== beamStaff(event) && tupleCmp(g.events[g.events.length - 1].end, event.start) <= 0).map(([k]) => k);
  return candidates.length === 1 ? candidates[0] : null;
}

function writeBeams(notes: Note[]): void {
  const counts = notes.map(beamCount);
  notes.forEach((note, index) => {
    for (let level = 1; level <= counts[index]; level++) {
      const hasPrevious = index > 0 && counts[index - 1] >= level;
      const hasNext = index < notes.length - 1 && counts[index + 1] >= level;
      const beam = hasPrevious && hasNext ? 'continue' : hasPrevious ? 'end' : hasNext ? 'begin' : index === 0 ? 'forward hook' : 'backward hook';
      note.beams.push([level, beam]);
    }
  });
}

type Run = [Note[], Fraction, Fraction][];

function markTuplets(part: Part): void {
  const whole = 4 * part.divisions;
  if (whole <= 0) return;
  for (const measure of part.measures) {
    const byVoice = new Map<number, Note[][]>();
    for (const chord of measure.chords()) {
      if (chord[0].isGrace) continue;
      if (!byVoice.has(chord[0].voice)) byVoice.set(chord[0].voice, []);
      byVoice.get(chord[0].voice)!.push(chord);
    }
    for (const chords of byVoice.values()) {
      let run: Run = [];
      let runFormat: [number, number] | null = null;
      const sorted = chords.map((c, i) => [c, i] as const).sort((a, b) => a[0][0].start - b[0][0].start || a[1] - b[1]).map(([c]) => c);
      for (const chord of sorted) {
        const tuplet = chord.filter((n) => n.timeModification !== null);
        const chordFormat = tuplet.length ? tuplet[0].timeModification : null;
        const same = chordFormat === runFormat || (!!chordFormat && !!runFormat && chordFormat[0] === runFormat[0] && chordFormat[1] === runFormat[1]);
        if (!same && run.length) { markRun(run); run = []; }
        runFormat = chordFormat;
        if (tuplet.length) run.push([tuplet, new Fraction(chord[0].start, whole), new Fraction(tuplet[0].duration ?? 0, whole)]);
      }
      if (run.length) markRun(run);
    }
  }
}

function markRun(run: Run): void {
  const byLength = splitRun(run, (_s, total) => total);
  const byGrid = splitRun(run, (_s, _t, end) => end);
  const [tuplets, leftOver] = byLength[1].length <= byGrid[1].length ? byLength : byGrid;
  if (leftOver.length) tuplets.push([leftOver[0], leftOver[leftOver.length - 1]]);
  for (const [first, last] of tuplets) {
    for (const n of run[first][0]) n.tuplets.push('start');
    for (const n of run[last][0]) n.tuplets.push('stop');
  }
}

function splitRun(run: Run, measure: (start: Fraction, total: Fraction, end: Fraction) => Fraction): [[number, number][], number[]] {
  const tuplets: [number, number][] = [];
  let pending: number[] = [];
  let total = new Fraction(0);
  run.forEach(([, start, duration], index) => {
    pending.push(index);
    total = total.add(duration);
    const d = measure(start, total, start.add(duration)).d;
    if ((d & (d - 1)) === 0) { tuplets.push([pending[0], index]); pending = []; total = new Fraction(0); }
  });
  return [tuplets, pending];
}

const PASSES = [rebalanceVoices, convertTies, addAccidentals, addStems, convertBeams, markTuplets];

function shortenMeasureRestsInPickup(parts: Part[]): void {
  if (parts.some((p) => !p.measures.length || p.divisions <= 0)) return;
  const played = parts.filter((p) => p.measures[0].notes().some((n) => !n.isRest)).map((p) => new Fraction(p.measures[0].end(), p.divisions));
  if (!played.length) return;
  const pickup = maxF(played, played[0]);
  for (const part of parts) {
    const measure = part.measures[0];
    const duration = Math.max(1, truncF(pickup.mul(part.divisions)));
    const notes = measure.notes();
    if (!notes.length) {
      for (const staff of part.hasTwoStaves ? [1, 2] : [1]) {
        const n = new Note(staff, staff === 1 ? 1 : 5);
        n.isMeasureRest = true;
        n.duration = duration;
        measure.items.push(n);
      }
      continue;
    }
    if (notes.every((n) => n.isMeasureRest) && new Fraction(measure.end(), part.divisions).gt(pickup)) for (const n of notes) n.duration = duration;
  }
}

// ---------------------------------------------------------------- XML

type Node = XmlElement | { comment: string };

export class XmlElement {
  children: Node[] = [];
  constructor(public tag: string, public attrib: [string, string][] = [], public text: string | null = null) {}
  sub(tag: string, text: unknown = null, attrib: [string, string][] = []): XmlElement {
    const e = new XmlElement(tag, attrib, text === null || text === undefined ? null : String(text));
    this.children.push(e);
    return e;
  }
}

const escapeText = (s: string) => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const escapeAttrib = (s: string) => escapeText(s).replaceAll('"', '&quot;').replaceAll('\r', '&#13;').replaceAll('\n', '&#10;').replaceAll('\t', '&#09;');

/** As xml.etree.ElementTree writes it: no indentation, empty elements as <tag />. */
export function serialize(e: XmlElement): string {
  const out: string[] = [];
  const walk = (n: Node) => {
    if ('comment' in n) { out.push(`<!--${n.comment}-->`); return; }
    out.push(`<${n.tag}`);
    for (const [k, v] of n.attrib) out.push(` ${k}="${escapeAttrib(v)}"`);
    if (n.text || n.children.length) {
      out.push('>');
      if (n.text) out.push(escapeText(n.text));
      for (const c of n.children) walk(c);
      out.push(`</${n.tag}>`);
    } else out.push(' />');
  };
  walk(e);
  return out.join('');
}

function writePart(part: Part): XmlElement {
  const xml = new XmlElement('part', [['id', part.id]]);
  part.measures.forEach((measure, number) => {
    const writer = new MeasureWriter(xml.sub('measure', null, [['number', String(measure.number)]]));
    if (number === 0) writer.header = [part.divisions, part.hasTwoStaves];
    writer.write(measure);
  });
  return xml;
}

const itemTime = (i: Item) => (i instanceof Note ? i.start : (i as { time: number }).time);

class MeasureWriter {
  cursor = 0;
  header: [number, boolean] | null = null;
  constructor(private xml: XmlElement) {}

  write(measure: Measure): void {
    for (const item of measure.items) if (item instanceof NewSystem) this.xml.sub('print', null, [['new-system', 'yes']]);
    const barlines = measure.items.filter((i): i is Barline => i instanceof Barline);
    for (const b of barlines) if (b.location === 'left') writeBarline(this.xml, b);
    for (const voice of voicesOf(measure)) {
      this.moveTo(0);
      // itertools.groupby: attributes at the same time are one <attributes>
      let group: Item[] = [];
      let groupKey: unknown = undefined;
      const keyOf = (i: Item) => (isAttribute(i) ? `a${i.time}` : i);
      for (const item of voice) {
        const k = keyOf(item);
        if (group.length && k === groupKey) group.push(item);
        else { if (group.length) this.writeItems(group); group = [item]; groupKey = k; }
      }
      if (group.length) this.writeItems(group);
    }
    const right = barlines.filter((b) => b.location !== 'left');
    if (right.length) this.moveTo(Math.max(this.cursor, measure.end()));
    for (const b of right) writeBarline(this.xml, b);
  }

  private writeItems(items: Item[]): void {
    const item = items[0];
    if (item instanceof Note) {
      if (!item.isChord) { this.moveTo(item.start); this.cursor = item.end; }
      writeNote(this.xml, item);
      return;
    }
    this.moveTo(itemTime(item));
    if (item instanceof Dynamics) writeDynamics(this.xml, item);
    else if (item instanceof OctaveShift) writeOctaveShift(this.xml, item);
    else if (item instanceof Metronome) writeMetronome(this.xml, item);
    else { writeAttributes(this.xml, items as Attribute[], this.header); this.header = null; }
  }

  private moveTo(time: number): void {
    if (time < this.cursor) this.xml.sub('backup').sub('duration', this.cursor - time);
    else if (time > this.cursor) this.xml.sub('forward').sub('duration', time - this.cursor);
    this.cursor = time;
  }
}

function voicesOf(measure: Measure): Item[][] {
  const byVoice = new Map<number, Item[]>();
  const notes = measure.notes().map((n, i) => [n, i] as const).sort((a, b) => a[0].voice - b[0].voice || a[1] - b[1]).map(([n]) => n);
  for (const n of notes) { if (!byVoice.has(n.voice)) byVoice.set(n.voice, []); byVoice.get(n.voice)!.push(n); }
  const voices = byVoice.size ? [...byVoice.values()] : [[]];
  const firstOnStaff = new Map<number, number>();
  voices.forEach((voice, index) => { for (const i of voice) if (i instanceof Note && !firstOnStaff.has(i.staff)) firstOnStaff.set(i.staff, index); });
  for (const item of measure.items) {
    if (item instanceof Dynamics || item instanceof OctaveShift) voices[firstOnStaff.get(item.staff) ?? 0].push(item);
    else if (isAttribute(item) || item instanceof Metronome) voices[0].push(item);
  }
  const order = (i: Item): [number, number] => (i instanceof Note ? [i.start, 1] : [itemTime(i), 0]);
  return voices.map((voice) => voice.map((it, i) => [it, i] as const).sort((a, b) => tupleCmp(order(a[0]), order(b[0])) || a[1] - b[1]).map(([it]) => it));
}

function writeNote(parent: XmlElement, note: Note): void {
  const xml = parent.sub('note');
  if (note.isGrace) xml.sub('grace');
  if (note.isChord) xml.sub('chord');
  if (note.pitch === null) xml.sub('rest', null, note.isMeasureRest ? [['measure', 'yes']] : []);
  else {
    const p = xml.sub('pitch');
    p.sub('step', note.pitch.step);
    if (note.pitch.alter !== null) p.sub('alter', note.pitch.alter);
    p.sub('octave', note.pitch.octave);
  }
  if (note.duration !== null) xml.sub('duration', note.duration);
  for (const tie of note.ties) xml.sub('tie', null, [['type', tie]]);
  xml.sub('voice', note.voice);
  if (note.type !== null) xml.sub('type', note.type);
  for (let i = 0; i < note.dots; i++) xml.sub('dot');
  if (note.accidental !== null) xml.sub('accidental', note.accidental);
  if (note.timeModification) {
    const t = xml.sub('time-modification');
    t.sub('actual-notes', note.timeModification[0]);
    t.sub('normal-notes', note.timeModification[1]);
  }
  if (note.stem !== null) xml.sub('stem', note.stem);
  xml.sub('staff', note.staff);
  for (const [number, beam] of note.beams) xml.sub('beam', beam, [['number', String(number)]]);
  writeNotations(xml, note);
  if (note.imagePosition) xml.children.push({ comment: ` imgpos: ${note.imagePosition[0]}, ${note.imagePosition[1]} ` });
}

function writeNotations(noteXml: XmlElement, note: Note): void {
  const parts = [note.ties, note.slurs, note.tuplets, note.ornaments, note.articulations, note.direct];
  if (!parts.some((p) => p.length) && !note.hasTremolo) return;
  const xml = noteXml.sub('notations');
  for (const tie of note.ties) xml.sub('tied', null, [['type', tie]]);
  for (const s of note.slurs) xml.sub('slur', null, s.number ? [['type', s.type], ['number', String(s.number)]] : [['type', s.type]]);
  for (const t of note.tuplets) xml.sub('tuplet', null, [['type', t]]);
  if (note.ornaments.length || note.hasTremolo) {
    const o = xml.sub('ornaments');
    for (const [tag, attrib, text] of note.ornaments) o.sub(tag, text, Object.entries(attrib));
    if (note.hasTremolo) o.sub('tremolo', 3, [['type', 'single']]);
  }
  if (note.articulations.length) {
    const a = xml.sub('articulations');
    for (const tag of note.articulations) a.sub(tag);
  }
  for (const tag of note.direct) xml.sub(tag);
}

function writeAttributes(parent: XmlElement, items: Attribute[], header: [number, boolean] | null): void {
  const xml = parent.sub('attributes');
  if (header) xml.sub('divisions', header[0]);
  for (const k of items) if (k instanceof Key) xml.sub('key', null, k.staff ? [['number', String(k.staff)]] : []).sub('fifths', k.fifths);
  for (const t of items) if (t instanceof Time) { const e = xml.sub('time'); e.sub('beats', t.beats); e.sub('beat-type', t.beatType); }
  if (header && header[1]) { xml.sub('staves', 2); xml.sub('part-symbol', 'brace'); }
  for (const c of items) {
    if (!(c instanceof Clef)) continue;
    const e = xml.sub('clef', null, [['number', String(c.staff)]]);
    e.sub('sign', c.sign);
    e.sub('line', c.line);
    if (c.octaveChange !== 0) e.sub('clef-octave-change', c.octaveChange);
  }
  for (const r of items) if (r instanceof MultipleRest) xml.sub('measure-style').sub('multiple-rest', r.measures);
}

function writeDynamics(parent: XmlElement, d: Dynamics): void {
  const direction = parent.sub('direction', null, [['placement', 'below']]);
  const xml = direction.sub('direction-type').sub('dynamics');
  for (const [tag, text] of d.marks) xml.sub(tag, text);
  direction.sub('staff', d.staff);
}

function writeOctaveShift(parent: XmlElement, s: OctaveShift): void {
  const direction = parent.sub('direction', null, [['placement', s.placement]]);
  direction.sub('direction-type').sub('octave-shift', null, [['type', s.type], ['size', '8'], ['number', String(s.staff)]]);
  direction.sub('staff', s.staff);
}

function writeMetronome(parent: XmlElement, m: Metronome): void {
  const direction = parent.sub('direction');
  const xml = direction.sub('direction-type').sub('metronome');
  xml.sub('beat-unit', 'quarter');
  xml.sub('per-minute', m.perMinute);
  direction.sub('sound', null, [['tempo', String(m.tempo)]]);
}

function writeBarline(parent: XmlElement, b: Barline): void {
  const xml = parent.sub('barline', null, [['location', b.location]]);
  // The last child of each kind wins
  let style: BarStyle | undefined, ending: Ending | undefined, repeat: Repeat | undefined;
  for (const c of b.children) { if (c instanceof BarStyle) style = c; else if (c instanceof Ending) ending = c; else repeat = c; }
  if (style) xml.sub('bar-style', style.style);
  if (ending) xml.sub('ending', null, [['type', ending.type], ['number', String(ending.number)]]);
  if (repeat) xml.sub('repeat', null, [['direction', repeat.direction]]);
}

// ---------------------------------------------------------------- generator

export interface XmlGeneratorArguments { largePage?: boolean; metronome?: number; tempo?: number }

const partId = (index: number) => `P${index + 1}`;

function partMetadata(twoStaves: boolean): [string, string, string, number] {
  return twoStaves ? ['Piano', 'Piano', 'keyboard.piano', 1] : ['Voice', 'Voice', 'voice', 54];
}

function buildPartList(twoStaves: boolean[]): XmlElement {
  const list = new XmlElement('part-list');
  twoStaves.forEach((two, part) => {
    const id = partId(part);
    const [name, instrument, sound, program] = partMetadata(two);
    const sp = list.sub('score-part', null, [['id', id]]);
    sp.sub('part-name', name);
    const si = sp.sub('score-instrument', null, [['id', `${id}-I1`]]);
    si.sub('instrument-name', instrument);
    si.sub('instrument-sound', sound);
    const mi = sp.sub('midi-instrument', null, [['id', `${id}-I1`]]);
    mi.sub('midi-channel', part + 1);
    mi.sub('midi-program', program);
    mi.sub('volume', 100);
    mi.sub('pan', 0);
  });
  return list;
}

/** generate_xml: the score as an element tree. */
export function generateXml(args: XmlGeneratorArguments, staffs: EncodedSymbol[][], title: string, inheritedTimes: (TimeSignature | null)[] | null = null): XmlElement {
  const root = new XmlElement('score-partwise', [['version', '4.0']]);
  const work = root.sub('work');
  work.sub('work-title', title);
  root.sub('identification').sub('encoding').sub('software', 'homr');
  const defaults = root.sub('defaults');
  if (args.largePage) {
    const layout = defaults.sub('page-layout');
    layout.sub('page-height', '300');
    layout.sub('page-width', '110');
  }
  const parts = staffs.map((staff, index) => new Part(partId(index), staff.some((s) => isLowerPosition(s.position))));
  root.children.push(buildPartList(parts.map((p) => p.hasTwoStaves)));
  const metronome = args.metronome ? new Metronome(args.metronome, args.tempo ? args.tempo : args.metronome) : null;
  parts.forEach((part, index) => {
    const inherited = inheritedTimes && index < inheritedTimes.length ? inheritedTimes[index] : null;
    new PartBuilder(staffs[index], part, index === 0 ? metronome : null, inherited).build();
    for (const complete of PASSES) complete(part);
  });
  shortenMeasureRestsInPickup(parts);
  root.children.push(...parts.map(writePart));
  return root;
}

/** The MusicXML text, as homr writes it. */
export function generateMusicXml(args: XmlGeneratorArguments, staffs: EncodedSymbol[][], title: string, inheritedTimes: (TimeSignature | null)[] | null = null): string {
  return `<?xml version='1.0' encoding='utf-8'?>\n${serialize(generateXml(args, staffs, title, inheritedTimes))}`;
}

/** The last time signature of each part, to continue a score on the next page. */
export function lastTimeSignatures(root: XmlElement): (TimeSignature | null)[] {
  const result: (TimeSignature | null)[] = [];
  const iter = function* (e: XmlElement, tag: string): Generator<XmlElement> {
    if (e.tag === tag) yield e;
    for (const c of e.children) if (!('comment' in c)) yield* iter(c, tag);
  };
  const findText = (e: XmlElement, tag: string) => { const c = e.children.find((x): x is XmlElement => !('comment' in x) && x.tag === tag); return c ? (c.text ?? '') : ''; };
  for (const part of iter(root, 'part')) {
    const times = [...iter(part, 'time')];
    const last = times[times.length - 1];
    result.push(last ? [findText(last, 'beats'), findText(last, 'beat-type')] : null);
  }
  return result;
}
