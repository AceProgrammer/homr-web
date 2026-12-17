// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
//
// A small exact fraction, like Python's fractions.Fraction, for note durations.

const gcd = (a: number, b: number): number => {
  a = Math.abs(a); b = Math.abs(b);
  while (b) [a, b] = [b, a % b];
  return a;
};

export class Fraction {
  readonly n: number;
  readonly d: number;
  constructor(n: number, d = 1) {
    if (d === 0) throw new Error('Fraction with denominator 0');
    if (!Number.isInteger(n) || !Number.isInteger(d)) throw new Error(`Fraction needs whole numbers: ${n}/${d}`);
    if (d < 0) { n = -n; d = -d; }
    const g = gcd(n, d) || 1;
    this.n = n / g; this.d = d / g;
  }
  static of(v: Fraction | number): Fraction { return v instanceof Fraction ? v : new Fraction(v); }
  add(o: Fraction | number): Fraction { const b = Fraction.of(o); return new Fraction(this.n * b.d + b.n * this.d, this.d * b.d); }
  sub(o: Fraction | number): Fraction { const b = Fraction.of(o); return new Fraction(this.n * b.d - b.n * this.d, this.d * b.d); }
  mul(o: Fraction | number): Fraction { const b = Fraction.of(o); return new Fraction(this.n * b.n, this.d * b.d); }
  div(o: Fraction | number): Fraction { const b = Fraction.of(o); return new Fraction(this.n * b.d, this.d * b.n); }
  cmp(o: Fraction | number): number { const b = Fraction.of(o); return Math.sign(this.n * b.d - b.n * this.d); }
  eq(o: Fraction | number): boolean { return this.cmp(o) === 0; }
  lt(o: Fraction | number): boolean { return this.cmp(o) < 0; }
  gt(o: Fraction | number): boolean { return this.cmp(o) > 0; }
  le(o: Fraction | number): boolean { return this.cmp(o) <= 0; }
  ge(o: Fraction | number): boolean { return this.cmp(o) >= 0; }
  valueOf(): number { return this.n / this.d; }
  toString(): string { return this.d === 1 ? `${this.n}` : `${this.n}/${this.d}`; }
}
