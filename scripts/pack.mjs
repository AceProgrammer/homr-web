// Packs the music reader for a web app: node scripts/pack.mjs --out <folder> [--models <homr folder>]
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
//
// Writes <out>/<version>/manifest.json and the files cut into gzip parts of at most 2 MB, so a download that stops
// carries on where it stopped, and the licence texts beside them. Every file is checked against the checksum it
// must have: homr 1.0.0's six full-size models (never the fp16 ones), onnxruntime-web 1.31.1 (one thread, wasm) and
// opencv.js 5.0.0. The models come from homr's own install ("homr --init"): --models is the homr folder in its
// site-packages, or it is found from the HOMR setting (the homr program in a Python virtual environment).
import { build } from 'esbuild';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const HOMR_VERSION = '1.0.0';
const PART = 2 * 1024 * 1024;
// Never .bin, .zip or .gz: download managers on Windows take those from the browser, and the web app waits for ever.
const ENDING = '.part';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : undefined; };

const MODELS = {
  'segnet.onnx': ['segmentation/segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx', '6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d'],
  'encoder.onnx': ['transformer/encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx', '5d3e126bf82659119f043d02e175049fb6caee258d10722655baa2e5dbbc0101'],
  'decoder.onnx': ['transformer/decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx', 'a9ec701ded132e720807b1d0910bc6ee0677cba1c2807a4d4c82cdf5ba48c691'],
  'numbers.onnx': ['number_recognition/numbers_v1.onnx', '9631b7de3c1300f1388d1580d1ed455a9bf19bf4c65be68c16da93ee5b4f8f48'],
  'pieces.onnx': ['staff_relations/staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx', '24c77f647cb0f8f01480089c2f43648c7aead76e75d0ab26667445f3e2fd3f65'],
  'relations.onnx': ['staff_relations/staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx', '893336b40287303b335b3c9ff9c678316e6f00d95e87973fe12cd0e4d0b2a582'],
};
const RUNTIME = {
  'opencv.js': ['node_modules/@techstark/opencv-js/dist/opencv.js', 'b873c8211421da7b9bf41ae157a923f05a46a0b8d3e5904c44c6f3ad6d39a1bd'],
  'ortwasm.js': ['node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs', '51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd'],
  'ortcpu.wasm': ['node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d'],
};
const LICENCES = {
  'homr-LICENSE.txt': 'LICENSE',
  'homr-LICENSE_EXCEPTION.md': 'LICENSE_EXCEPTION.md',
  'homr-LICENSE_WEIGHTS.md': 'LICENSE_WEIGHTS.md',
  // LICENSE_WEIGHTS.md refers to both of these: homr's FAQ, and the full CC BY-SA 4.0 text.
  'homr-LICENSE_FAQ.md': 'LICENSE_FAQ.md',
  'homr-weights-LICENSE.txt': 'licences/CC-BY-SA-4.0.txt',
  'onnxruntime-web-LICENSE.txt': 'licences/onnxruntime-LICENSE.txt',
  'opencv-js-LICENSE.txt': 'node_modules/@techstark/opencv-js/LICENSE',
};

const sha256 = (b) => createHash('sha256').update(b).digest('hex');

function findModels() {
  const given = arg('--models');
  if (given) return given;
  const program = process.env.HOMR;
  if (!program) throw new Error('Say where homr is: --models <the homr folder in site-packages>, or set HOMR to the homr program.');
  const venv = resolve(dirname(program), '..');
  const win = join(venv, 'Lib', 'site-packages', 'homr');
  if (existsSync(win)) return win;
  const lib = join(venv, 'lib');
  for (const py of existsSync(lib) ? readdirSync(lib) : []) {
    const p = join(lib, py, 'site-packages', 'homr');
    if (existsSync(p)) return p;
  }
  throw new Error(`homr's folder wasn't found beside ${program}: give it with --models.`);
}

function checked(file, want, name) {
  if (!existsSync(file)) throw new Error(`${name}: ${file} is missing${file.includes('node_modules') ? ' (run npm install here first)' : ' (run homr --init first)'}`);
  const bytes = readFileSync(file);
  const got = sha256(bytes);
  if (got !== want) throw new Error(`${name}: ${file} isn't the expected file (checksum ${got.slice(0, 12)}…, expected ${want.slice(0, 12)}…)`);
  return bytes;
}

const outRoot = arg('--out');
if (!outRoot) throw new Error('Usage: node scripts/pack.mjs --out <folder> [--models <homr folder>]');
const out = join(resolve(outRoot), HOMR_VERSION);
const modelDir = findModels();

const files = {};
for (const [name, [path, sum]] of Object.entries(RUNTIME)) files[name] = checked(join(root, path), sum, name);
for (const [name, [path, sum]] of Object.entries(MODELS)) files[name] = checked(join(modelDir, path), sum, name);
const worker = await build({
  entryPoints: [join(root, 'src/worker.ts')], bundle: true, format: 'iife', target: 'es2022', minify: true, write: false, legalComments: 'inline',
  banner: { js: '/* homr-web: homr 1.0.0 (https://github.com/liebharc/homr) in TypeScript. AGPL-3.0 with the homr app permission; source and licences beside this file. */' },
});
files['homr-worker.js'] = Buffer.from(worker.outputFiles[0].contents);

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, 'parts'), { recursive: true });
const manifest = { format: 1, homr: HOMR_VERSION, reader: JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version, files: [], licences: Object.keys(LICENCES), download: 0, size: 0 };
const order = ['homr-worker.js', 'opencv.js', 'ortwasm.js', 'ortcpu.wasm', ...Object.keys(MODELS)];
for (const name of order) {
  const raw = files[name];
  const gz = gzipSync(raw, { level: 9 });
  const parts = [];
  for (let o = 0, i = 0; o < gz.length; o += PART, i++) {
    const part = gz.subarray(o, o + PART);
    const path = `parts/${name.replace(/\.[^.]+$/, '')}-${i}${ENDING}`;
    writeFileSync(join(out, path), part);
    parts.push({ path, size: part.length, sha256: sha256(part) });
  }
  manifest.files.push({ name, size: raw.length, sha256: sha256(raw), gzip: true, parts });
  manifest.download += gz.length;
  manifest.size += raw.length;
  console.log(`${name.padEnd(16)} ${(raw.length / 1e6).toFixed(1).padStart(6)} MB, ${(gz.length / 1e6).toFixed(1).padStart(6)} MB to download, ${parts.length} part${parts.length > 1 ? 's' : ''}`);
}
for (const [name, path] of Object.entries(LICENCES)) {
  if (!existsSync(join(root, path))) throw new Error(`${name}: ${path} is missing`);
  writeFileSync(join(out, name), readFileSync(join(root, path)));
}
writeFileSync(join(out, 'manifest.json'), JSON.stringify(manifest, null, 1));
console.log(`Written to ${out}: ${(manifest.download / 1e6).toFixed(1)} MB to download, ${(manifest.size / 1e6).toFixed(1)} MB once unpacked.`);
