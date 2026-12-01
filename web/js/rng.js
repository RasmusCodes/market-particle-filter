// @ts-check
/**
 * Counter-based random numbers shared bit-for-bit with src/marketpf/rng.py (Philox4x32-10).
 *
 * block i = Philox(counter = (i mod 2^32, i div 2^32, stream, 0), key = (seed mod 2^32, seed div 2^32))
 * double  = ((a >>> 5) * 2^26 + (b >>> 6)) / 2^53            two 32-bit words -> 53 random bits in [0, 1)
 * random(n) consumes ceil(n/2) blocks; standardNormal(n) consumes n blocks (Box-Muller cosine branch).
 */

const M0 = 0xD2511F53, M1 = 0xCD9E8D57, W0 = 0x9E3779B9, W1 = 0xBB67AE85;
const TWO_POW_M53 = 1 / 9007199254740992;

/** high 32 bits of the 64-bit product of two uint32 values */
function mulhi32(a, b) {
  const aLo = a & 0xffff, aHi = a >>> 16, bLo = b & 0xffff, bHi = b >>> 16;
  const lolo = aLo * bLo, lohi = aLo * bHi, hilo = aHi * bLo, hihi = aHi * bHi;
  const cross = (lolo >>> 16) + (lohi & 0xffff) + (hilo & 0xffff);
  return (hihi + (lohi >>> 16) + (hilo >>> 16) + Math.floor(cross / 65536)) >>> 0;
}

/**
 * One Philox4x32 block.
 * @param {number[]} ctr four uint32 counter words
 * @param {number[]} key two uint32 key words
 * @param {number} [rounds]
 * @returns {number[]} four uint32 words
 */
export function philox4x32(ctr, key, rounds = 10) {
  let c0 = ctr[0] >>> 0, c1 = ctr[1] >>> 0, c2 = ctr[2] >>> 0, c3 = ctr[3] >>> 0;
  let k0 = key[0] >>> 0, k1 = key[1] >>> 0;
  for (let r = 0; r < rounds; r++) {
    const hi0 = mulhi32(M0, c0), lo0 = Math.imul(M0, c0) >>> 0;
    const hi1 = mulhi32(M1, c2), lo1 = Math.imul(M1, c2) >>> 0;
    const n0 = (hi1 ^ c1 ^ k0) >>> 0, n2 = (hi0 ^ c3 ^ k1) >>> 0;
    c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
    k0 = (k0 + W0) >>> 0; k1 = (k1 + W1) >>> 0;
  }
  return [c0, c1, c2, c3];
}

export class CounterRNG {
  /** @param {number} seed integer in [0, 2^53) @param {number} [stream] */
  constructor(seed = 0, stream = 0) {
    this.seed = seed;
    this.stream = stream >>> 0;
    this.key = [seed % 4294967296 >>> 0, Math.floor(seed / 4294967296) >>> 0];
    this.counter = 0;
  }

  _block() {
    const i = this.counter++;
    return philox4x32([i % 4294967296 >>> 0, Math.floor(i / 4294967296) >>> 0, this.stream, 0], this.key);
  }

  /** @param {number} a @param {number} b */
  static _double(a, b) {
    return ((a >>> 5) * 67108864 + (b >>> 6)) * TWO_POW_M53;
  }

  /** @param {number} n @returns {Float64Array} uniforms in [0, 1) */
  random(n) {
    const out = new Float64Array(n);
    const nb = Math.ceil(n / 2);
    for (let b = 0; b < nb; b++) {
      const w = this._block();
      out[2 * b] = CounterRNG._double(w[0], w[1]);
      if (2 * b + 1 < n) out[2 * b + 1] = CounterRNG._double(w[2], w[3]);
    }
    return out;
  }

  /** @param {number} n @returns {Float64Array} standard normals */
  standardNormal(n) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const w = this._block();
      const u1 = CounterRNG._double(w[0], w[1]), u2 = CounterRNG._double(w[2], w[3]);
      out[i] = Math.sqrt(-2 * Math.log1p(-u1)) * Math.cos(2 * Math.PI * u2);
    }
    return out;
  }
}
