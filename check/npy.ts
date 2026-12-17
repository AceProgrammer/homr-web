// Reads numpy .npy files (for checking the port against homr's own steps).
import fs from 'node:fs';

export interface Npy { shape: number[]; dtype: string; data: Uint8Array | Float32Array | Float64Array | Int32Array | BigInt64Array | Int16Array }

export function readNpy(path: string): Npy {
  const b = fs.readFileSync(path);
  const hlen = b.readUInt16LE(8);
  const header = b.subarray(10, 10 + hlen).toString('latin1');
  const dtype = /'descr': '([^']+)'/.exec(header)![1];
  const shape = /'shape': \(([^)]*)\)/.exec(header)![1].split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  const body = b.subarray(10 + hlen);
  const buf = body.buffer.slice(body.byteOffset, body.byteOffset + body.length);
  const map: Record<string, (x: ArrayBuffer) => Npy['data']> = {
    '|u1': (x) => new Uint8Array(x), '|b1': (x) => new Uint8Array(x), '<f4': (x) => new Float32Array(x), '<f8': (x) => new Float64Array(x),
    '<i4': (x) => new Int32Array(x), '<i8': (x) => new BigInt64Array(x), '<i2': (x) => new Int16Array(x),
  };
  return { shape, dtype, data: map[dtype](buf) };
}
