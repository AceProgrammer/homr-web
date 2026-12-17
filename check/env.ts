// Loads opencv.js and onnxruntime-web (wasm, one thread) in Node, as the browser will.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import type { OnnxModel } from '../src/segnet';

const require = createRequire(import.meta.url);
// onnxruntime-web's one-thread wasm build, the same files scripts/pack.mjs packs (ortwasm.js and ortcpu.wasm).
const ORT = fileURLToPath(new URL('../node_modules/onnxruntime-web/dist/', import.meta.url));
// homr's own models: HOMR_MODELS is the homr folder in its Python environment's site-packages (run homr --init first).
const MODELS = process.env.HOMR_MODELS ? path.join(process.env.HOMR_MODELS, path.sep) : '';

export async function loadCv(): Promise<any> {
  const cvp = require('@techstark/opencv-js');
  if (cvp instanceof Promise) return await cvp;
  return await new Promise((r) => { if (cvp.Mat) r(cvp); else cvp.onRuntimeInitialized = () => r(cvp); });
}

let ort: any;
export async function loadOrt(): Promise<any> {
  if (ort) return ort;
  ort = await import(pathToFileURL(path.join(ORT, 'ort.wasm.bundle.min.mjs')).href);
  ort.env.wasm.wasmBinary = fs.readFileSync(path.join(ORT, 'ort-wasm-simd-threaded.wasm'));
  ort.env.wasm.numThreads = 1;
  return ort;
}

export const modelFiles = {
  segnet: MODELS + 'segmentation/segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx',
  encoder: MODELS + 'transformer/encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx',
  decoder: MODELS + 'transformer/decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx',
  numbers: MODELS + 'number_recognition/numbers_v1.onnx',
  pieces: MODELS + 'staff_relations/staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx',
  relations: MODELS + 'staff_relations/staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx',
};

export async function loadModel(file: string): Promise<OnnxModel> {
  if (!MODELS) throw new Error('Set HOMR_MODELS to the homr folder in site-packages (run homr --init there first).');
  const o = await loadOrt();
  const s = await o.InferenceSession.create(new Uint8Array(fs.readFileSync(file)), { executionProviders: ['wasm'] });
  return {
    async run(inputs) {
      const feeds: Record<string, any> = {};
      for (const [k, v] of Object.entries(inputs)) feeds[k] = new o.Tensor(v.type ?? (v.data instanceof BigInt64Array ? 'int64' : v.data instanceof Int32Array ? 'int32' : 'float32'), v.data, v.dims);
      const r = await s.run(feeds);
      const out: Record<string, any> = {};
      for (const [k, t] of Object.entries<any>(r)) out[k] = { data: t.data, dims: t.dims };
      return out;
    },
  };
}
