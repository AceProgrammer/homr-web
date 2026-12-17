// Runs the packed music reader's worker (homr-worker.js) in Node with the packed files, as a browser would:
//   node check/worker.mjs <packed folder>/1.0.0 <dump dir> <homr's .musicxml>
// URL.createObjectURL gives data: URLs here, so importScripts and import() of the downloaded scripts work in Node.
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';
// opencv.js takes Node for what it is and wants require.
globalThis.require = createRequire(import.meta.url);
globalThis.__dirname = '/tmp';
globalThis.__filename = '/tmp/opencv.js';
import { readNpy } from './npy.ts';

const [dir, dump, refFile] = process.argv.slice(2);
const manifest = JSON.parse(fs.readFileSync(`${dir}/manifest.json`, 'utf8'));
const blobOf = (f) => f.parts.map((p) => new Blob([fs.readFileSync(`${dir}/${p.path}`)]));
const urls = new Map();
URL.createObjectURL = (blob) => { const id = `blob:test/${urls.size}`; urls.set(id, blob); return id; };
URL.revokeObjectURL = () => {};
const dataUrl = async (id) => `data:text/javascript;base64,${Buffer.from(await urls.get(id).arrayBuffer()).toString('base64')}`;

const messages = [];
let onMessage = () => {};
const self = globalThis;
globalThis.self = globalThis;
self.postMessage = (m) => { messages.push(m); onMessage(m); };
const workerFile = manifest.files.find((f) => f.name === 'homr-worker.js');
const workerSource = new TextDecoder().decode(await new Response(new Blob(blobOf(workerFile)).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
// import(url) inside the worker: point it at a data: URL of the same blob.
// importScripts is synchronous in a browser; here it waits for the blob's text.
const patched = workerSource.replace(/\bimport\(/g, 'globalThis.__import(').replace('self.importScripts(', 'await globalThis.__importScripts(');
globalThis.__importScripts = async (id) => vm.runInThisContext(await urls.get(id).text(), { filename: 'opencv.js' });
globalThis.__import = async (id) => import(await dataUrl(id));
vm.runInThisContext(patched, { filename: 'homr-worker.js' });

const files = Object.fromEntries(manifest.files.filter((f) => f.name !== 'homr-worker.js').map((f) => [f.name, { parts: blobOf(f), sha256: f.sha256, gzip: f.gzip }]));
const t0 = performance.now();
const ready = new Promise((ok, no) => { onMessage = (m) => { if (m.type === 'ready') ok(m); if (m.type === 'error') no(new Error(m.message)); }; });
self.onmessage({ data: { type: 'init', files } });
await ready;
console.log('loaded in', Math.round(performance.now() - t0), 'ms;', messages.filter((m) => m.type === 'loading').length, 'files checked');

const n = readNpy(`${dump}/input.npy`);
const t1 = performance.now();
const result = new Promise((ok, no) => { onMessage = (m) => { if (m.type === 'result') ok(m); if (m.type === 'error') no(new Error(m.message)); }; });
self.onmessage({ data: { type: 'read', id: 1, image: { width: n.shape[1], height: n.shape[0], channels: n.shape[2] ?? 1, data: n.data } } });
const r = await result;
const plain = (s) => s.replace(/<work>.*?<\/work>/, '').replace(/<!-- imgpos[^>]*-->/g, '');
const progress = messages.filter((m) => m.type === 'progress');
console.log(dump, plain(r.musicXml) === plain(fs.readFileSync(refFile, 'utf8')) ? 'same notes as homr' : 'DIFFERENT', `| ${r.seconds} s in the worker, ${Math.round((performance.now() - t1) / 1000)} s here | ${progress.length} progress messages, e.g.`, JSON.stringify(progress.find((m) => m.progress.symbol)?.progress));
