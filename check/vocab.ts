// Compares the vocabularies with homr's (vocab.json from py/vocab.py).
import fs from 'node:fs';
import { Vocabulary, kernToSymbolDuration, EncodedSymbol } from '../src/vocabulary';
const want = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const v = new Vocabulary() as any;
for (const k of ['rhythm', 'lift', 'articulation', 'pitch', 'slur', 'position']) {
  const mine = Object.fromEntries(v[k]);
  console.log(k, JSON.stringify(mine) === JSON.stringify(want[k]) ? 'same' : 'DIFFER', v[k].size);
}
let bad = 0;
for (const [r, f] of Object.entries<any>(want.durations)) {
  const d = new EncodedSymbol(r).getDuration();
  if (`${d.fraction}` !== f.fraction || d.kern !== f.kern || d.dots !== f.dots || d.actualNotes !== f.actual) { bad++; console.log(r, `${d.fraction}`, f); }
  const t = new EncodedSymbol(r).removeTuplet().rhythm;
  if (t !== f.untuplet) { bad++; console.log('tuplet', r, t, f.untuplet); }
}
console.log('durations', bad ? `${bad} differ` : 'same');
