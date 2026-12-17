// The music reader's Web Worker: an app hands it the downloaded files, then photos to read.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
//
// Built as a classic worker (scripts/pack.mjs), so opencv.js can be loaded with importScripts.
//
// Messages in:
//   { type: 'init', files: { [name]: { parts: Blob[]; sha256: string; gzip: boolean } } }
//       the files of manifest.json except this worker: opencv.js, ortwasm.js, ortcpu.wasm and the six models
//   { type: 'read', id, image: { width, height, channels, data: Uint8Array }, inheritedTimes? }
//       channels 1 (grey), 3 (BGR, as homr reads a photo) or 4 (RGBA, as a canvas gives it)
// Messages out:
//   { type: 'loading', done, total }      files unpacked and checked so far
//   { type: 'ready', version }
//   { type: 'progress', id, progress }    see HomrProgress; a symbol is sent as { rhythm, pitch, position, lift }
//   { type: 'result', id, musicXml, lastTimes, seconds }
//   { type: 'error', id?, message, kind }  kind: 'no-music' (no staff found), 'files' (a file is damaged), 'failed'
import { type HomrModels, type HomrProgress, NoStaffDetectedError, readSheetMusic } from './homr';
import type { CV, Image } from './image';
import type { TimeSignature } from './musicXml';
import type { OnnxModel } from './segnet';

export const HOMR_VERSION = '1.0.0';
const MODEL_NAMES = ['segnet', 'encoder', 'decoder', 'numbers', 'pieces', 'relations'] as const;

interface FileIn { parts: Blob[]; sha256: string; gzip: boolean }
type InitMessage = { type: 'init'; files: Record<string, FileIn> };
type ReadMessage = { type: 'read'; id: number; image: { width: number; height: number; channels: number; data: Uint8Array }; inheritedTimes?: (TimeSignature | null)[] | null };

declare const self: { postMessage(m: unknown, transfer?: Transferable[]): void; onmessage: ((e: { data: InitMessage | ReadMessage }) => void) | null; importScripts?(...urls: string[]): void; cv?: unknown };

class DamagedFile extends Error {}

const post = (m: unknown) => self.postMessage(m);

async function unpack(name: string, f: FileIn): Promise<Uint8Array<ArrayBuffer>> {
  let stream: ReadableStream<Uint8Array> = new Blob(f.parts).stream();
  if (f.gzip) stream = stream.pipeThrough(new DecompressionStream('gzip') as unknown as ReadableWritablePair<Uint8Array, Uint8Array>);
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (hash !== f.sha256) throw new DamagedFile(`${name} is damaged`);
  return bytes;
}

async function loadCv(source: Uint8Array<ArrayBuffer>): Promise<CV> {
  const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
  try { self.importScripts!(url); } finally { URL.revokeObjectURL(url); }
  const cv = self.cv as { then?: unknown; Mat?: unknown; onRuntimeInitialized?: () => void };
  if (typeof cv.then === 'function') return (await (cv as unknown as Promise<CV>)) as CV;
  if (cv.Mat) return cv as unknown as CV;
  return await new Promise<CV>((resolve) => { cv.onRuntimeInitialized = () => resolve(cv as unknown as CV); });
}

// onnxruntime-web, as ortwasm.js exports it; only what is used here.
interface Ort {
  env: { wasm: { wasmBinary?: Uint8Array; numThreads?: number; proxy?: boolean } };
  InferenceSession: { create(model: Uint8Array, options: object): Promise<{ run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown; dims: readonly number[] }>> }> };
  Tensor: new (type: string, data: unknown, dims: readonly number[]) => unknown;
}

async function loadOrt(module: Uint8Array<ArrayBuffer>, wasm: Uint8Array): Promise<Ort> {
  const url = URL.createObjectURL(new Blob([module], { type: 'text/javascript' }));
  const ort = (await import(/* @vite-ignore */ url)) as Ort;
  ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  return ort;
}

async function session(ort: Ort, bytes: Uint8Array): Promise<OnnxModel> {
  const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  return {
    async run(inputs) {
      const feeds: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(inputs)) {
        const type = v.type ?? (v.data instanceof BigInt64Array ? 'int64' : v.data instanceof Int32Array ? 'int32' : 'float32');
        feeds[k] = new ort.Tensor(type, v.data, v.dims);
      }
      const r = await s.run(feeds);
      const out: Record<string, { data: never; dims: number[] }> = {};
      for (const [k, t] of Object.entries(r)) out[k] = { data: t.data as never, dims: [...t.dims] };
      return out;
    },
  } as OnnxModel;
}

/** The photo as homr reads it: three channels, blue green red. */
export function toBgr(image: ReadMessage['image']): Image {
  const { width: w, height: h, channels, data } = image;
  if (channels === 3) return { w, h, c: 3, data };
  const out = new Uint8Array(w * h * 3);
  if (channels === 1) {
    for (let i = 0, j = 0; i < w * h; i++, j += 3) out[j] = out[j + 1] = out[j + 2] = data[i];
  } else {
    for (let i = 0, j = 0, k = 0; i < w * h; i++, j += 3, k += 4) { out[j] = data[k + 2]; out[j + 1] = data[k + 1]; out[j + 2] = data[k]; }
  }
  return { w, h, c: 3, data: out };
}

/** The symbol just read, as plain data. */
function progressOut(p: HomrProgress) {
  if (p.phase !== 'read' || !p.symbol) return p;
  const s = p.symbol;
  return { ...p, symbol: { rhythm: s.rhythm, pitch: s.pitch, lift: s.lift, position: s.position } };
}

let loaded: Promise<{ cv: CV; models: HomrModels }> | null = null;
let queue: Promise<unknown> = Promise.resolve();

async function init(m: InitMessage): Promise<{ cv: CV; models: HomrModels }> {
  const need = ['opencv.js', 'ortwasm.js', 'ortcpu.wasm', ...MODEL_NAMES.map((n) => `${n}.onnx`)];
  const missing = need.filter((n) => !m.files[n]);
  if (missing.length) throw new DamagedFile(`missing ${missing.join(', ')}`);
  let done = 0;
  const step = async (name: string) => { const b = await unpack(name, m.files[name]); post({ type: 'loading', done: ++done, total: need.length }); return b; };
  const cv = await loadCv(await step('opencv.js'));
  const ort = await loadOrt(await step('ortwasm.js'), await step('ortcpu.wasm'));
  const models = {} as Record<(typeof MODEL_NAMES)[number], OnnxModel>;
  for (const n of MODEL_NAMES) models[n] = await session(ort, await step(`${n}.onnx`));
  return { cv, models };
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    loaded = init(m);
    loaded.then(
      () => post({ type: 'ready', version: HOMR_VERSION }),
      (err) => { loaded = null; post({ type: 'error', message: String((err as Error).message ?? err), kind: err instanceof DamagedFile ? 'files' : 'failed' }); },
    );
    return;
  }
  if (m.type === 'read') {
    // One photo at a time: the models are large, and a second reading at once would only slow both.
    queue = queue.then(async () => {
      if (!loaded) { post({ type: 'error', id: m.id, message: 'the music reader is not loaded', kind: 'failed' }); return; }
      try {
        const { cv, models } = await loaded;
        const started = performance.now();
        const result = await readSheetMusic(cv, models, toBgr(m.image), {
          inheritedTimes: m.inheritedTimes ?? null,
          onProgress: (p) => post({ type: 'progress', id: m.id, progress: progressOut(p) }),
        });
        post({ type: 'result', id: m.id, musicXml: result.musicXml, lastTimes: result.lastTimes, seconds: Math.round((performance.now() - started) / 100) / 10 });
      } catch (err) {
        post({ type: 'error', id: m.id, message: String((err as Error).message ?? err), kind: err instanceof NoStaffDetectedError ? 'no-music' : 'failed' });
      }
    });
  }
};
