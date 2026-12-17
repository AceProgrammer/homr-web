// The numpy reductions homr uses, computed in the same order as numpy so results match to the last bit.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.

/** np.sum of float64 values (numpy's pairwise summation). */
export function sum(a: ArrayLike<number>, start = 0, n = a.length - start): number {
  if (n < 8) {
    let r = 0;
    for (let i = 0; i < n; i++) r += a[start + i];
    return r;
  }
  if (n <= 128) {
    const r = [0, 1, 2, 3, 4, 5, 6, 7].map((j) => a[start + j]);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[start + i + j];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[start + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return sum(a, start, n2) + sum(a, start + n2, n - n2);
}

export function mean(a: ArrayLike<number>): number {
  return sum(a) / a.length;
}

/** np.std (population). */
export function std(a: ArrayLike<number>): number {
  const m = mean(a);
  const d = Array.from(a, (v) => { const x = v - m; return x * x; });
  return Math.sqrt(sum(d) / a.length);
}

export function median(a: ArrayLike<number>): number {
  const s = Float64Array.from(a).sort();
  const n = s.length, m = n >> 1;
  if (!n) return NaN;
  return n % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function diff(a: number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < a.length; i++) out.push(a[i] - a[i - 1]);
  return out;
}

/** Index of the first smallest value. */
export function argmin(a: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] < a[best]) best = i;
  return best;
}

export function argmax(a: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

/** Python's floor division for numbers. */
export const floorDiv = (a: number, b: number): number => Math.floor(a / b);

/** Python's % for numbers (the sign of the divisor). */
export const pyMod = (a: number, b: number): number => ((a % b) + b) % b;

/** Python's range(start, stop, step) as an array. */
export function range(start: number, stop: number, step = 1): number[] {
  const out: number[] = [];
  if (step > 0) for (let i = start; i < stop; i += step) out.push(i);
  else for (let i = start; i > stop; i += step) out.push(i);
  return out;
}

const view = new DataView(new ArrayBuffer(8));
/** x as m * 2^e with m a signed BigInt integer. */
function split(x: number): [bigint, number] {
  view.setFloat64(0, x);
  const hi = view.getUint32(0), lo = view.getUint32(4);
  const neg = hi >>> 31, be = (hi >>> 20) & 0x7ff;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  let e: number;
  if (be === 0) e = -1074; // zero or subnormal
  else { m |= 1n << 52n; e = be - 1075; }
  return [neg ? -m : m, e];
}

/** a*b+c in float64 with a single rounding (a fused multiply-add), exact via BigInt. */
export function fma64(a: number, b: number, c: number): number {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return a * b + c;
  if (a === 0 || b === 0) return a * b + c;
  if (c === 0) return a * b;
  const [ma, ea] = split(a), [mb, eb] = split(b), [mc, ec] = split(c);
  const ep = ea + eb, e = Math.min(ep, ec);
  const t = ((ma * mb) << BigInt(ep - e)) + (mc << BigInt(ec - e));
  if (t === 0n) return 0;
  if (e < -1022 || e > 900) return a * b + c; // far outside what homr meets; avoid scaling trouble
  return Number(t) * 2 ** e; // Number(BigInt) rounds to nearest even; the power of two scales exactly
}

/** numpy's `m @ [x, y, 1]` for a 2x3 float64 matrix and a float32 point (OpenBLAS dgemv's rounding). */
export function matVec23(m: ArrayLike<number>, x: number, y: number): [number, number] {
  const fx = Math.fround(x), fy = Math.fround(y);
  return [fma64(m[0], fx, m[1] * fy) + m[2], fma64(m[3], fx, m[4] * fy) + m[5]];
}
