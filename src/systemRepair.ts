// Port of homr/system_repair.py: repairs the grouping of staffs into systems before the transcription.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import * as constants from './constants';
import { pyRound } from './image';
import { MultiStaff, type Staff } from './model';
import * as np from './np';

/** A layout: is_grandstaff of each staff, written as a string of "1" and "0" (a Python tuple of bools). */
type Layout = string;

const flatten = (rows: MultiStaff[]): Staff[] => rows.flatMap((r) => r.staffs);
export const layoutOf = (row: MultiStaff): Layout => row.staffs.map((s) => (s.isGrandstaff ? '1' : '0')).join('');
const isUniform = (rows: MultiStaff[]): boolean => new Set(rows.map(layoutOf)).size === 1;
const grandCount = (l: Layout): number => [...l].filter((c) => c === '1').length;

/** collections.Counter, which keeps the order of first insertion. */
class Counter {
  m = new Map<Layout, number>();
  add(k: Layout): void { this.m.set(k, (this.m.get(k) ?? 0) + 1); }
  get(k: Layout): number { return this.m.get(k) ?? 0; }
  get size(): number { return this.m.size; }
  /** most_common: by count, ties in the order of insertion. */
  mostCommon(): [Layout, number][] { return [...this.m.entries()].map((e, i) => [e, i] as const).sort((a, b) => b[0][1] - a[0][1] || a[1] - b[1]).map((x) => x[0]); }
}

function mostCommon(c: Counter): Layout | null {
  if (!c.size) return null;
  const [first, second] = c.mostCommon();
  if (second && second[1] === first[1]) return null;
  return first[0];
}

/** Python's ordering of tuples of bools. */
function compareLayouts(a: Layout, b: Layout): number {
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  return a.length - b.length;
}

function verticalGap(upper: Staff, lower: Staff): number | null {
  const up = new Map<number, (typeof upper.grid)[number]>();
  for (const p of upper.grid) up.set(pyRound(p.x), p);
  const gaps: number[] = [];
  for (const p of lower.grid) { const u = up.get(pyRound(p.x)); if (u) gaps.push(p.y[0] - u.y[u.y.length - 1]); }
  return gaps.length ? np.median(gaps) : null;
}

const pairKey = (a: Staff, b: Staff, ids: Map<Staff, number>): string => `${ids.get(a)}:${ids.get(b)}`;

function idsOf(rows: MultiStaff[]): Map<Staff, number> {
  const ids = new Map<Staff, number>();
  flatten(rows).forEach((s) => { if (!ids.has(s)) ids.set(s, ids.size); });
  return ids;
}

function possibleGrandstaffs(rows: MultiStaff[], strict: boolean, guessLoneStaffs = true): Set<string> {
  const flat = flatten(rows);
  const ids = idsOf(rows);
  const systemOf = new Map<Staff, number>();
  rows.forEach((r, i) => r.staffs.forEach((s) => systemOf.set(s, i)));
  const lines = constants.numberOfLinesOnAStaff;
  const grandGaps: number[] = [];
  for (const s of flat) if (s.isGrandstaff) for (const p of s.grid) if (p.y.length === 2 * lines) grandGaps.push(((p.y[lines] - p.y[lines - 1]) * (lines - 1)) / (p.y[lines - 1] - p.y[0]));
  const maxGap = grandGaps.length ? 1.5 * np.median(grandGaps) : Infinity;
  const pairs = np.range(0, flat.length - 1).map((i) => [flat[i], flat[i + 1]] as const);
  const measured = pairs.map(([u, l]) => verticalGap(u, l));
  const gaps = pairs.map(([u, l], i) => measured[i] ?? l.minY - u.maxY);
  const result = new Set<string>();
  pairs.forEach(([upper, lower], i) => {
    const gap = measured[i];
    const unit = Math.min(upper.averageUnitSize, lower.averageUnitSize);
    if (upper.isGrandstaff || lower.isGrandstaff || gap === null || gap > maxGap * unit) return;
    const neighbors = [i - 1, i + 1].filter((j) => j >= 0 && j < gaps.length && !flat[j].isGrandstaff && !flat[j + 1].isGrandstaff).map((j) => gaps[j]);
    const connected = systemOf.get(upper) === systemOf.get(lower);
    const lone = [upper, lower].every((s) => rows[systemOf.get(s)!].staffs.length === 1);
    const guess = !strict && (guessLoneStaffs || !lone);
    if (guess || connected || neighbors.every((n) => gap < 0.8 * n)) result.add(pairKey(upper, lower, ids));
  });
  return result;
}

function fitToLayout(staffs: Staff[], layout: Layout, grand: Set<string>, ids: Map<Staff, number>): Staff[] | null {
  const result: Staff[] = [];
  let i = 0;
  for (const c of layout) {
    const isGrand = c === '1';
    if (i < staffs.length && staffs[i].isGrandstaff === isGrand) { result.push(staffs[i]); i++; }
    else if (isGrand && i + 1 < staffs.length && !staffs[i].isGrandstaff && !staffs[i + 1].isGrandstaff && grand.has(pairKey(staffs[i], staffs[i + 1], ids))) {
      result.push(staffs[i].merge(staffs[i + 1]));
      i += 2;
    } else return null;
  }
  return i === staffs.length ? result : null;
}

function fitNeighbors(rows: MultiStaff[], start: number, layout: Layout, grand: Set<string>, ids: Map<Staff, number>): [Staff[], number] | null {
  for (let end = start + 1; end <= rows.length; end++) {
    const group = flatten(rows.slice(start, end));
    if (group.length > 2 * layout.length) return null;
    if (!layout.includes('1') && group.length === end - start && end - start > 1) continue;
    const fitted = fitToLayout(group, layout, grand, ids);
    if (fitted) return [fitted, end];
  }
  return null;
}

function repairSystems(rows: MultiStaff[], layout: Layout, strict = false, guessLoneStaffs = true): MultiStaff[] {
  const grand = possibleGrandstaffs(rows, strict, guessLoneStaffs);
  const ids = idsOf(rows);
  const result: MultiStaff[] = [];
  let i = 0;
  while (i < rows.length) {
    if (layoutOf(rows[i]) === layout) { result.push(rows[i]); i++; continue; }
    const row = rows[i].staffs;
    const repeats = Math.floor(row.length / layout.length);
    if (repeats > 1 && layoutOf(rows[i]) === layout.repeat(repeats) && !rows[i].certain) {
      for (let k = 0; k < row.length; k += layout.length) result.push(new MultiStaff(row.slice(k, k + layout.length), []));
      i++;
      continue;
    }
    const fit = fitNeighbors(rows, i, layout, grand, ids);
    if (!fit) { result.push(rows[i]); i++; }
    else { result.push(new MultiStaff(fit[0], [])); i = fit[1]; }
  }
  return result;
}

function repairScore(rows: MultiStaff[], layout: Layout): number {
  const systemOf = new Map<Staff, MultiStaff>();
  for (const r of rows) for (const s of r.staffs) systemOf.set(s, r);
  let score = 0;
  for (const row of repairSystems(rows, layout, true)) {
    if (layoutOf(row) !== layout) continue;
    const contradicts = row.staffs.map((s) => systemOf.get(s)).some((src) => !src || !src.staffs.every((s) => row.staffs.includes(s)));
    score += (row.staffs.length + grandCount(layout)) * (contradicts ? 0.5 : 1);
  }
  return score;
}

function mixedLayouts(rows: MultiStaff[]): Counter {
  const mixed = new Counter();
  for (const r of rows) if (new Set(layoutOf(r)).size > 1) mixed.add(layoutOf(r));
  for (let i = 0; i + 1 < rows.length; i++) {
    const pair = layoutOf(rows[i]) + layoutOf(rows[i + 1]);
    if (pair === '01' || pair === '10') mixed.add(pair);
  }
  return mixed;
}

function isShownByMixedSystems(rows: MultiStaff[], layout: Layout): boolean {
  const mixed = mixedLayouts(rows);
  return mostCommon(mixed) === layout && mixed.get(layout) > 1;
}

function commonLayout(rows: MultiStaff[]): Layout | null {
  const mixed = mixedLayouts(rows);
  const top = mostCommon(mixed);
  if (top !== null && mixed.get(top) > 1) return top;
  const counts = new Counter();
  for (const r of rows) counts.add(layoutOf(r));
  const all = [...new Set([...counts.m.keys(), ...mixed.m.keys()])].sort(compareLayouts);
  const candidates = all.filter((l) => !(l.length > 1 && !l.includes('0') && counts.get(l) < 2));
  if (!candidates.length) return null;
  let best = candidates[0], bestKey = [repairScore(rows, best), counts.get(best)];
  for (const l of candidates.slice(1)) {
    const key = [repairScore(rows, l), counts.get(l)];
    if (key[0] > bestKey[0] || (key[0] === bestKey[0] && key[1] > bestKey[1])) { best = l; bestKey = key; }
  }
  return best;
}

function dropSingleStaffAtEnd(rows: MultiStaff[], layout: Layout): MultiStaff[] {
  const single = rows.filter((r) => layoutOf(r) === '0');
  const onlyGrand = !layout.includes('0');
  if (!onlyGrand || single.length !== 1 || single[0] !== rows[rows.length - 1] || rows.length < 3) return rows;
  return rows.slice(0, -1);
}

function findPeriodicCore(flat: Staff[]): [number, number, number] | null {
  const layout = flat.map((s) => s.isGrandstaff);
  const n = layout.length;
  let best: [number, number, number, number] | null = null;
  for (let period = 1; period <= Math.floor(n / 2); period++) {
    for (let front = 0; front <= period; front++) {
      for (let back = 0; back <= period; back++) {
        const core = layout.slice(front, n - back);
        if (core.length < 2 * period || core.length % period !== 0) continue;
        let same = true;
        for (let i = 0; i < core.length && same; i++) if (core[i] !== core[i % period]) same = false;
        if (!same) continue;
        const cand: [number, number, number, number] = [front + back, period, front, back];
        if (!best || cand[0] < best[0] || (cand[0] === best[0] && cand[1] < best[1])) best = cand;
      }
    }
  }
  return best ? [best[1], best[2], best[3]] : null;
}

function regroupByPattern(rows: MultiStaff[]): MultiStaff[] | null {
  const flat = flatten(rows);
  const core = findPeriodicCore(flat);
  if (!core) return null;
  const [period, front, back] = core;
  const end = flat.length - back;
  const pattern = new Set(flat.slice(front, front + period).map((s) => s.isGrandstaff));
  const trimmed = front > 0 || back > 0;
  const nothingGrouped = rows.every((r) => r.staffs.length === 1);
  if (pattern.size !== 2 || (trimmed && !nothingGrouped)) return null;
  const result = flat.slice(0, front).map((s) => new MultiStaff([s], []));
  for (let i = front; i < end; i += period) result.push(new MultiStaff(flat.slice(i, i + period), []));
  result.push(...flat.slice(end).map((s) => new MultiStaff([s], [])));
  return result;
}

function convertToLayout(row: MultiStaff, layout: Layout): MultiStaff | null {
  if (layoutOf(row) === layout) return row;
  const singles: Staff[] = [];
  for (const s of row.staffs) {
    const parts = s.isGrandstaff ? s.split() : [s];
    if (!parts) return null;
    singles.push(...parts);
  }
  let k = 0;
  const staffs: Staff[] = [];
  for (const c of layout) {
    // next() of an exhausted iterator raises StopIteration in homr; layouts here always fit
    let staff = singles[k++];
    if (c === '1') {
      const lower = singles[k++];
      if (verticalGap(staff, lower) === null) return null;
      staff = staff.merge(lower);
    }
    staffs.push(staff);
  }
  return new MultiStaff(staffs, row.connections, row.certain);
}

function unifyGrandStaffs(rows: MultiStaff[]): MultiStaff[] {
  const perSystem = new Set(rows.map((r) => r.staffs.reduce((n, s) => n + (s.isGrandstaff ? 2 : 1), 0)));
  if (perSystem.size !== 1) return rows;
  const counts = new Counter();
  for (const r of rows) counts.add(layoutOf(r));
  const layout = mostCommon(counts);
  if (layout === null) return rows;
  const result: MultiStaff[] = [];
  for (const r of rows) {
    const c = convertToLayout(r, layout);
    if (!c) return rows;
    result.push(c);
  }
  return result;
}

/** Repairs the grouping of staffs into systems towards the layout most systems share. */
export function repairSystemsOfPage(rows: MultiStaff[]): MultiStaff[] {
  rows = unifyGrandStaffs(rows);
  if (isUniform(rows) && rows[0].staffs.length > 1) return rows;
  const layout = commonLayout(rows);
  const repaired = layout === null ? rows : repairSystems(rows, layout, false, isShownByMixedSystems(rows, layout));
  if (!isUniform(repaired) && !rows.some((r) => r.certain)) {
    const regrouped = regroupByPattern(rows);
    if (regrouped) return regrouped;
  }
  return layout === null ? repaired : dropSingleStaffAtEnd(repaired, layout);
}

