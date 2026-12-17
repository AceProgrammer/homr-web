// The iteration order of a Python set of small non-negative ints (CPython 3.12), where homr's results depend on it.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.

const LINEAR_PROBES = 9, PERTURB_SHIFT = 5, MINSIZE = 8;

function insertClean(table: (number | null)[], v: number): void {
  const mask = table.length - 1;
  let perturb = v, i = v & mask;
  for (;;) {
    if (table[i] === null) { table[i] = v; return; }
    if (i + LINEAR_PROBES <= mask) {
      for (let j = 1; j <= LINEAR_PROBES; j++) if (table[i + j] === null) { table[i + j] = v; return; }
    }
    perturb = Math.floor(perturb / 2 ** PERTURB_SHIFT);
    i = (i * 5 + 1 + perturb) & mask;
  }
}

/** list(set(values)) for ints 0 <= v < 2**30. */
export function pySetOrder(values: number[]): number[] {
  let table: (number | null)[] = new Array(MINSIZE).fill(null);
  let used = 0;
  for (const v of values) {
    if (table.includes(v)) continue;
    insertClean(table, v);
    used++;
    const mask = table.length - 1;
    if (used * 5 >= mask * 3) {
      let size = MINSIZE;
      const minused = used > 50000 ? used * 2 : used * 4;
      while (size <= minused) size *= 2;
      const old = table;
      table = new Array(size).fill(null);
      for (const e of old) if (e !== null) insertClean(table, e);
    }
  }
  return table.filter((e): e is number => e !== null);
}
