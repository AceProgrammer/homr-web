// Compares the MusicXML writer with homr's on random voices from py/fuzz8.py: npx tsx check/fuzz8.ts <file.jsonl> [-v]
import fs from 'node:fs';
import { EncodedSymbol } from '../src/vocabulary';
import { generateMusicXml } from '../src/musicXml';

type S = { r: string; p: string; l: string; a: string; s: string; pos: string; ic: number[] | null };
const verbose = process.argv.includes('-v');
let same = 0, bothErr = 0, bad = 0, n = 0;
for (const line of fs.readFileSync(process.argv[2], 'utf8').split('\n')) {
  if (!line) continue;
  const rec = JSON.parse(line) as { voices: S[][]; xml?: string; error?: string };
  n++;
  const voices = rec.voices.map((v) => v.map((s) => {
    const e = new EncodedSymbol(s.r, s.p, s.l, s.a, s.s, s.pos, null);
    if (s.ic) e.imageCoordinates = [s.ic[0], s.ic[1]];
    return e;
  }));
  let got: string | null = null, err: string | null = null;
  try { got = generateMusicXml({}, voices, ''); } catch (e) { err = (e as Error).message; }
  if (rec.xml !== undefined && got === rec.xml) { same++; continue; }
  if (rec.error !== undefined && err !== null) { bothErr++; continue; }
  bad++;
  if (bad <= 3 || verbose) {
    console.log(`case ${n - 1}: homr ${rec.error ?? 'xml'} / mine ${err ?? 'xml'}`);
    if (got && rec.xml) {
      let i = 0; while (got[i] === rec.xml[i]) i++;
      console.log('  homr:', rec.xml.slice(Math.max(0, i - 200), i + 120));
      console.log('  mine:', got.slice(Math.max(0, i - 200), i + 120));
    }
  }
}
console.log(`${n} cases: ${same} identical, ${bothErr} both refused, ${bad} differ`);
