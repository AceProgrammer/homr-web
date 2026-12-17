// Port of homr/find_peaks.py.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.

export function findPeaks(values: number[], height?: number, distance?: number, prominence?: number): number[] {
  const n = values.length;
  if (n < 3) return [];
  let peaks: number[] = [];
  let i = 1;
  while (i < n - 1) {
    if (values[i] > values[i - 1]) {
      let j = i;
      while (j < n - 1 && values[j] === values[j + 1]) j++;
      if (j < n - 1 && values[j] > values[j + 1]) peaks.push(Math.floor((i + j) / 2));
      i = j + 1;
    } else if (values[i] === values[i - 1]) {
      let j = i;
      while (j < n - 1 && values[j] === values[j + 1]) j++;
      if (j < n - 1 && values[j] > values[j + 1]) peaks.push(Math.floor((i + j) / 2));
      i = j + 1;
    } else {
      i++;
    }
  }
  if (!peaks.length) return [];
  if (height !== undefined) peaks = peaks.filter((p) => values[p] >= height);
  if (!peaks.length) return [];
  if (prominence !== undefined) {
    peaks = peaks.filter((peak) => {
      let leftMin = values[peak];
      for (let k = peak - 1; k >= 0; k--) { if (values[k] > values[peak]) break; leftMin = Math.min(leftMin, values[k]); }
      let rightMin = values[peak];
      for (let k = peak + 1; k < n; k++) { if (values[k] > values[peak]) break; rightMin = Math.min(rightMin, values[k]); }
      return values[peak] - Math.max(leftMin, rightMin) >= prominence;
    });
  }
  if (!peaks.length) return [];
  if (distance !== undefined && peaks.length > 1) {
    // np.argsort(x[peaks])[::-1]: highest first. For equal heights a stable sort reversed keeps the later peak first.
    const order = peaks.map((p, k) => k).sort((a, b) => values[peaks[a]] - values[peaks[b]]).reverse();
    const keep: number[] = [];
    for (const k of order) {
      const peak = peaks[k];
      if (!keep.length || keep.every((q) => Math.abs(q - peak) >= distance)) keep.push(peak);
    }
    peaks = keep.sort((a, b) => a - b);
  }
  return peaks;
}
