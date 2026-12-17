// Checks the MusicXML against homr's: npx tsx check/step8.ts <dump dir> [-v]
// Feeds homr's own voices (staff7.json), so only the MusicXML writer is compared.
import fs from 'node:fs';
import { EncodedSymbol } from '../src/vocabulary';
import { generateMusicXml } from '../src/musicXml';

const dir = process.argv[2];
const verbose = process.argv.includes('-v');
const ref = JSON.parse(fs.readFileSync(`${dir}/staff7.json`, 'utf8'));
type S = { r: string; p: string; l: string; a: string; s: string; pos: string; c: number[] | null; ic: number[] | null };
const voices = (ref.voices as S[][]).map((v) => v.map((s) => {
  const e = new EncodedSymbol(s.r, s.p, s.l, s.a, s.s, s.pos, s.c ? [s.c[0], s.c[1]] : null);
  if (s.ic) e.imageCoordinates = [s.ic[0], s.ic[1]];
  return e;
}));
const want = fs.readFileSync(`${dir}/page8.musicxml`, 'utf8');
let got: string;
try { got = generateMusicXml({}, voices, ''); } catch (e) { console.log(dir, 'ERROR', (e as Error).message); process.exit(0); }
fs.writeFileSync(`${dir}/page8.ts.musicxml`, got);
if (got === want) { console.log(dir, 'identical', got.length, 'chars'); process.exit(0); }
let i = 0;
while (i < got.length && got[i] === want[i]) i++;
console.log(dir, 'differs at char', i, 'of', want.length, '/', got.length);
console.log('  homr: ', want.slice(Math.max(0, i - 150), i + 150));
console.log('  mine: ', got.slice(Math.max(0, i - 150), i + 150));
if (verbose) console.log('');
