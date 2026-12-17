// Port of homr/transformer/staff2score.py, encoder_inference.py, decoder_inference.py and
// homr/staff_parsing_tromr.py: reads the symbols of one staff image with homr's transformer.
// Part of homr-web, a TypeScript port of homr 1.0.0 (https://github.com/liebharc/homr).
// Licensed under AGPL-3.0 with the homr app permission, see LICENSE and LICENSE_EXCEPTION.md.
import type { Image } from './image';
import type { OnnxModel } from './segnet';
import { EncodedSymbol, Vocabulary, isUpperOrHasNoPosition } from './vocabulary';

export const transformerConfig = {
  maxHeight: 256,
  maxWidth: 1280,
  maxSeqLen: 608,
  bosToken: 1,
  eosToken: 2,
  nonoteToken: 0,
  decoderDim: 512,
  decoderDepth: 8,
  decoderHeads: 8,
};

const MEAN = 0.7931, STD = 0.1738;

/** ConvertToArray: the gray staff image as the encoder's normalised float32 input. */
export function staffImageToInput(image: Image): Float32Array {
  const out = new Float32Array(image.w * image.h);
  for (let i = 0; i < out.length; i++) out[i] = (image.data[i * image.c] / 255 - MEAN) / STD;
  return out;
}

function argmax(a: Float32Array): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

function inverse(m: Map<string, number>): string[] {
  const r: string[] = [];
  for (const [k, v] of m) r[v] = k;
  return r;
}

/** Called after each decoder step with the symbol it read, or null at the end of the staff. */
export interface StaffReadProgress { (step: number, symbol: EncodedSymbol | null): void }

export class Staff2Score {
  private readonly vocab = new Vocabulary();
  private readonly inv = {
    rhythm: inverse(this.vocab.rhythm), pitch: inverse(this.vocab.pitch), lift: inverse(this.vocab.lift),
    articulation: inverse(this.vocab.articulation), slur: inverse(this.vocab.slur), position: inverse(this.vocab.position),
  };

  constructor(private readonly encoder: OnnxModel, private readonly decoder: OnnxModel) {}

  async predict(image: Image, onStep?: StaffReadProgress): Promise<EncodedSymbol[]> {
    const c = transformerConfig;
    const x = staffImageToInput(image);
    const enc = await this.encoder.run({ input: { data: x, dims: [1, 1, image.h, image.w] } });
    const context = enc.output.data as Float32Array;
    const ctxLen = enc.output.dims[1], dim = enc.output.dims[2];
    const contextReduced = context.slice(0, dim);

    const headDim = c.decoderDim / c.decoderHeads;
    // cache_out keeps its own shape: the cross-attention caches hold the whole context
    let cache: { data: Float32Array; dims: number[] }[] = Array.from({ length: c.decoderDepth * 4 }, () => ({ data: new Float32Array(0), dims: [1, c.decoderHeads, 0, headDim] }));
    let last = { rhythm: c.bosToken, pitch: c.nonoteToken, lift: c.nonoteToken, articulation: c.nonoteToken, slur: c.nonoteToken };
    const symbols: EncodedSymbol[] = [];
    const tok = (v: number) => ({ data: BigInt64Array.of(BigInt(v)), dims: [1, 1], type: 'int64' });

    for (let step = 0; step < c.maxSeqLen; step++) {
      const feeds: Parameters<OnnxModel['run']>[0] = {
        rhythms: tok(last.rhythm), pitchs: tok(last.pitch), lifts: tok(last.lift),
        articulations: tok(last.articulation), slurs: tok(last.slur),
        context: step === 0 ? { data: context, dims: [1, ctxLen, dim] } : { data: contextReduced, dims: [1, 1, dim] },
        cache_len: { data: BigInt64Array.of(BigInt(step)), dims: [1], type: 'int64' },
      };
      cache.forEach((v, i) => { feeds[`cache_in${i}`] = { data: v.data, dims: v.dims, type: 'float32' }; });
      const out = await this.decoder.run(feeds);
      cache = cache.map((_, i) => ({ data: out[`cache_out${i}`].data as Float32Array, dims: [...out[`cache_out${i}`].dims] }));

      const rhythm = argmax(out.out_rhythms.data as Float32Array);
      const pitch = argmax(out.out_pitchs.data as Float32Array);
      const lift = argmax(out.out_lifts.data as Float32Array);
      const articulation = argmax(out.out_articulations.data as Float32Array);
      const slur = argmax(out.out_slurs.data as Float32Array);
      const position = argmax(out.out_positions.data as Float32Array);
      if (rhythm === c.eosToken) { onStep?.(step, null); break; }
      const att = out.attention.data as Float32Array;
      // detokenize drops [BOS], [EOS] and [PAD]; none of the branches holds those names, so it keeps every token
      symbols.push(new EncodedSymbol(
        this.inv.rhythm[rhythm], this.inv.pitch[pitch], this.inv.lift[lift],
        this.inv.articulation[articulation], this.inv.slur[slur], this.inv.position[position],
        [att[0], att[1]],
      ));
      onStep?.(step, symbols[symbols.length - 1]);
      last = { rhythm, pitch, lift, articulation, slur };
    }
    return symbols;
  }
}

/** parse_staff_tromr: a single staff keeps only the symbols of its upper position. */
export async function parseStaffTromr(model: Staff2Score, staffImage: Image, isGrandstaff: boolean, onStep?: StaffReadProgress): Promise<EncodedSymbol[]> {
  const result = await model.predict(staffImage, onStep);
  return isGrandstaff ? result : result.filter((r) => isUpperOrHasNoPosition(r.position));
}
