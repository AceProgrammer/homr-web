// Loads homr's own predictions for a page from the dumps.
import { readNpy } from './npy';
import type { Image } from '../src/image';
import type { InputPredictions } from '../src/segnet';

export function npyImage(dir: string, name: string): Image {
  const n = readNpy(`${dir}/${name}.npy`);
  return { h: n.shape[0], w: n.shape[1], c: n.shape[2] ?? 1, data: n.data as Uint8Array };
}

export function loadPredictions(dir: string): InputPredictions {
  const g = (k: string) => npyImage(dir, 'pred_' + k);
  return { original: g('original'), preprocessed: g('preprocessed'), notehead: g('notehead'), symbols: g('symbols'), staff: g('staff'), clefsKeys: g('clefs_keys'), stemsRest: g('stems_rest') };
}
