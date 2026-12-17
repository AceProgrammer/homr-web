// The whole page from the photo: npx tsx check/page.ts <dump dir> <homr's .musicxml for the same photo>
// Compares with homr's command-line output, apart from the title, and reports how far the note positions differ.
import fs from 'node:fs';
import { readNpy } from './npy';
import { loadCv, loadModel, modelFiles } from './env';
import { readSheetMusic, type HomrProgress } from '../src/homr';
import type { Image } from '../src/image';

const [dir, refFile] = process.argv.slice(2);
const cv = await loadCv();
const n = readNpy(`${dir}/input.npy`);
let photo: Image = { h: n.shape[0], w: n.shape[1], c: n.shape[2] ?? 1, data: n.data as Uint8Array };
if (process.env.GRAY && photo.c === 3) {
  // As the app gives it: PageToKeys' grey (src/scan/measure/gray.ts, from RGB; input.npy is BGR), copied to 3 channels.
  const g = new Uint8Array(photo.h * photo.w * 3);
  for (let i = 0, j = 0; j < g.length; i += 3, j += 3) g[j] = g[j + 1] = g[j + 2] = (photo.data[i + 2] * 77 + photo.data[i + 1] * 150 + photo.data[i] * 29) >> 8;
  photo = { ...photo, data: g };
}
const models = {
  segnet: await loadModel(modelFiles.segnet), encoder: await loadModel(modelFiles.encoder), decoder: await loadModel(modelFiles.decoder),
  numbers: await loadModel(modelFiles.numbers), pieces: await loadModel(modelFiles.pieces), relations: await loadModel(modelFiles.relations),
};
const t0 = performance.now();
let steps = 0, lastPhase = '', staffsSeen = 0;
const onProgress = (p: HomrProgress) => {
  if (p.phase !== lastPhase) { lastPhase = p.phase; console.log(`  ${p.phase} at ${Math.round(performance.now() - t0)} ms`); }
  if (p.phase === 'read') { steps++; staffsSeen = Math.max(staffsSeen, p.staff + 1); }
};
const result = await readSheetMusic(cv, models, photo, { onProgress });
const seconds = (performance.now() - t0) / 1000;
fs.writeFileSync(`${dir}/page${process.env.GRAY ? '.gray' : ''}.ts.musicxml`, result.musicXml);
const plain = (s: string) => s.replace(/<work>.*?<\/work>/, '').replace(/<!-- imgpos[^>]*-->/g, '');
const pos = (s: string) => [...s.matchAll(/<!-- imgpos: (-?\d+), (-?\d+) -->/g)].map((m) => [+m[1], +m[2]]);
const want = fs.readFileSync(refFile, 'utf8');
const a = pos(result.musicXml), b = pos(want);
let maxd = 0;
for (let i = 0; i < Math.min(a.length, b.length); i++) maxd = Math.max(maxd, Math.abs(a[i][0] - b[i][0]), Math.abs(a[i][1] - b[i][1]));
const same = plain(result.musicXml) === plain(want);
console.log(dir, same ? 'same notes as homr' : 'DIFFERENT', `| ${a.length}/${b.length} positions, max ${maxd} px apart | ${staffsSeen} staffs, ${steps} steps, ${seconds.toFixed(1)} s`);
