// Bit-exact integer emulator of Duck BX (Recurrent-Depth Sparse-MoE Looped Transformer).
// Matches model/duck_fixed.py and rtl/duck_brain.v on release/duck_weights.bin (689 KiB).

export const D = 128;
export const KV = 64;
export const HEADS = 4;
export const HD = 16;
export const FF = 512;
export const VOCAB = 768;
export const CTX = 192;
export const HISTORY = 2;
export const EXPERTS = 14;
export const LOOPS = 4;

export const BOS = 0;
export const USER = 1;
export const DOC = 2;
export const SPECIALS = 48;

export const DATA_BASE = 0x50000;
export const VOCAB_BASE = 0x50000;
export const EMBED_BASE = 0x53000;
export const STREAM_BASE = 0x6B000;
export const LOOP_PARAM_BASE = 0x78000;
export const LOOP_PARAM_STRIDE = 0x400;
export const CORE_MAT_BASE = 0x79000;
export const UI_BASE = 0x7A800;
export const UI_SIZE = 0x200;
export const CODA_BASE = 0x7B000;
export const EXPERT_BASE = 0x8C000;
export const EXPERT_STRIDE = 0x8010;
export const FLASH_USED_END = EXPERT_BASE + EXPERTS * EXPERT_STRIDE; // 0xFC0E0
export const MIN_IMAGE_SIZE = FLASH_USED_END - DATA_BASE; // 704736

const POW2 = new Float64Array(40);
for (let k = 0; k < 40; k++) POW2[k] = 2 ** k;

// Lookup tables matching rtl/duck_exp.hex and rtl/duck_rsqrt.hex
export const EXP = new Int32Array(256);
for (let i = 0; i < 256; i++) {
  EXP[i] = Math.round(511 * Math.exp(-i / 32));
}

export const RSQRT = new Int32Array(256);
for (let i = 64; i < 256; i++) {
  RSQRT[i] = Math.round(32 * Math.sqrt(D) * 1024 / Math.sqrt(i + 0.5));
}

export const SPECIAL_NAMES = [
  "<bos>", "<user>", "<doc>", "<greeting>", "<bye>", "<who_are_you>",
  "<how_it_works>", "<thanks>", "<compliment>", "<insult>", "<silence_nudge>",
  "<quack_banter>", "<my_name_is>", "<smalltalk_mood>", "<vague_randomly>",
  "<vague_should>", "<vague_impossible>", "<worked_yesterday>",
  "<works_on_my_machine>", "<nothing_changed>", "<tried_everything>",
  "<restarted_it>", "<ask_duck_advice>", "<build_compile>", "<perf_slow>",
  "<rtfm_howto>", "<peripheral_input>", "<git_deploy_ops>", "<logs_error>",
  "<brownout_reset>", "<decoupling_noise>", "<voltage_level>", "<heat_thermal>",
  "<uart_serial>", "<i2c_pullup>", "<spi_mode>", "<usb_enum>", "<wiring_pins>",
  "<volatile_isr>", "<stack_memory>", "<watchdog_hang>", "<verilog_rtl>",
  "<fpga_timing>", "<bugs_c_logic>", "<race_condition>", "<what_changed_followup>",
  "<aha_found_it>", "<confused_lost>",
];

export const MOOD_NAMES = ["deadpan", "skeptical", "smug", "alert", "waiting"];

export const MOOD_FACES = ["(-_-)", "(o_-)", "(-_u)", "(O_O)", "(._.)"];

// Exact match to rtl/duck_moods.hex (64 entries)
export const MOOD_BY_TOK = new Uint8Array([
  0, 0, 0, 0, 2, 0, 0, 2, 2, 0, 4, 2, 0, 0, 1, 1,
  1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 3, 1, 3,
  3, 1, 1, 1, 1, 0, 3, 3, 3, 1, 3, 0, 1, 1, 2, 4,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]);

const HEAD_RECENCY_PENALTY = [0, 1, 0, 8];
const TWO32 = 0x100000000;

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

// Rounded arithmetic right shift: floor((x * m + 2^(s-1)) / 2^s)
function mulScalar(x, m, s) {
  if (s === 0) return x * m;
  return Math.floor((x * m + POW2[s - 1]) / POW2[s]);
}

function bitLength(n) {
  const hi = Math.floor(n / TWO32);
  return hi > 0 ? 64 - Math.clz32(hi) : 32 - Math.clz32(n >>> 0);
}

function unpackWeights(bytes, off, count) {
  if ((count & 3) !== 0) throw new Error(`Weight count not multiple of 4: ${count}`);
  const out = new Int8Array(count);
  const nBytes = count >>> 2;
  for (let i = 0; i < nBytes; i++) {
    const b = bytes[off + i];
    const base = i << 2;
    const c0 = (b >>> 6) & 3;
    const c1 = (b >>> 4) & 3;
    const c2 = (b >>> 2) & 3;
    const c3 = b & 3;
    out[base] = c0 === 3 ? -1 : c0;
    out[base + 1] = c1 === 3 ? -1 : c1;
    out[base + 2] = c2 === 3 ? -1 : c2;
    out[base + 3] = c3 === 3 ? -1 : c3;
  }
  return [out, off + nBytes];
}

function unpackI16(bytes, off, count) {
  const out = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    let v = (bytes[off + i * 2] << 8) | bytes[off + i * 2 + 1];
    if (v & 0x8000) v -= 0x10000;
    out[i] = v;
  }
  return [out, off + count * 2];
}

function matVecTernary(w, x, rows, cols, out) {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      const wv = w[base + c];
      if (wv === 1) acc += x[c];
      else if (wv === -1) acc -= x[c];
    }
    out[r] = acc;
  }
}

export class DuckCore {
  constructor() {
    this.vocabPieces = new Array(VOCAB).fill("");
    this.vocabBytes = new Array(VOCAB);
    this.uiBytes = new Uint8Array(UI_SIZE);

    this.embed = null; // Int8Array(VOCAB * D)
    this.kvM = [0, 0, 0];
    this.kvW = []; // 3 x Int8Array(2*KV * D)
    this.prelude = null;
    this.coda = null;
    this.coreBias = []; // 4 x [Int32Array(D), Int32Array(D)]
    this.coreTemp = []; // 4 x Uint8Array(HEADS)
    this.routerBias = []; // 4 x Int32Array(EXPERTS)
    this.coreQ = null;
    this.coreQs = [0, 0];
    this.coreO = null;
    this.coreOs = [0, 0];
    this.routerW = null;
    this.routerS = [0, 0];
    this.haltW = null;
    this.haltS = [0, 0];
    this.haltB = 0;
    this.copyW = null;
    this.copyS = [0, 0];
    this.copyTemp = [0, 0];
    this.copyBias = 0;
    this.match = new Int32Array(3);
    this.outW = null;
    this.outS = [0, 0];
    this.experts = []; // 14 x { up, us, down, ds }

    // Exact flash byte counts measured while unpacking the image
    this.regionBytes = {
      embed: D,
      kv: 0,
      stream: 0,
      loopParam: 0,
      coreMat: 0,
      coda: 0,
      expert: 0,
    };

    // Scratch buffers (zero per-step allocations in hot loops)
    this._x = new Int32Array(D);
    this._x0 = new Int32Array(D);
    this._h = new Int32Array(D);
    this._tmpD = new Int32Array(D);
    this._tmpKV = new Int32Array(KV);
    this._q = new Int32Array(KV);
    this._a = new Int32Array(KV);
    this._tmpFF = new Int32Array(FF);
    this._f = new Int32Array(FF);
    this._routerTmp = new Int32Array(EXPERTS);
    this._haltTmp = new Int32Array(1);
    this._logits = new Int32Array(VOCAB);
    this._kvAcc = new Int32Array(2 * KV);
    this._kvTmp = new Int32Array(2 * KV);
    this._attnScores = new Int32Array(CTX);
    this._attnWeights = new Int32Array(CTX);
    this._copyScores = new Int32Array(CTX);
    this._runFlags = new Uint8Array(CTX);

    // Conversation state
    this.k = new Int8Array(CTX * KV);
    this.v = new Int8Array(CTX * KV);
    this.ids = new Int16Array(CTX);
    this.typed = new Uint8Array(CTX);
    this.prev0 = new Int32Array(D);
    this.prev1 = new Int32Array(D);
    this.n = 0;
    this.turnStart = 0;
    this.typing = false;
    this.lfsr = 0xACE1;
    this.rw = [0, 0, 0, 0];
    this.lastLoops = LOOPS;
    this.lastExperts = [];
    this.lastHaltScores = [];
    this.reset();
  }

  static fromImage(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.length < MIN_IMAGE_SIZE) {
      throw new Error(`Invalid duck_weights.bin: expected >= ${MIN_IMAGE_SIZE} bytes, got ${bytes.length}`);
    }
    const core = new DuckCore();

    const unpackDense = (off) => {
      let bias0, bias1, q, o, up, down;
      [bias0, off] = unpackI16(bytes, off, D);
      const qs = [bytes[off], bytes[off + 1]];
      off += 2;
      [q, off] = unpackWeights(bytes, off, KV * D);
      const temp = new Uint8Array(HEADS);
      for (let i = 0; i < HEADS; i++) temp[i] = bytes[off + i];
      off += HEADS;
      const os = [bytes[off], bytes[off + 1]];
      off += 2;
      [o, off] = unpackWeights(bytes, off, D * KV);
      [bias1, off] = unpackI16(bytes, off, D);
      const us = [bytes[off], bytes[off + 1]];
      off += 2;
      [up, off] = unpackWeights(bytes, off, FF * D);
      const ds = [bytes[off], bytes[off + 1]];
      off += 2;
      [down, off] = unpackWeights(bytes, off, D * FF);
      return [{ q, qs, o, os, up, us, down, ds, bias0, bias1, temp }, off];
    };

    // 1. VOCAB_BASE: 768 x 16B [len, ascii_0..ascii_14]
    const vOff = VOCAB_BASE - DATA_BASE;
    for (let i = 0; i < VOCAB; i++) {
      const slotStart = vOff + i * 16;
      const ln = bytes[slotStart];
      const raw = bytes.slice(slotStart + 1, slotStart + 1 + ln);
      core.vocabBytes[i] = raw;
      let s = "";
      for (let j = 0; j < ln; j++) s += String.fromCharCode(raw[j]);
      core.vocabPieces[i] = s;
    }

    // 2. EMBED_BASE: 768 x 128 int8
    const eOff = EMBED_BASE - DATA_BASE;
    core.embed = new Int8Array(VOCAB * D);
    for (let i = 0; i < VOCAB * D; i++) {
      const u = bytes[eOff + i];
      core.embed[i] = u >= 128 ? u - 256 : u;
    }

    // 3. STREAM_BASE: shared KV + Prelude
    const streamStart = STREAM_BASE - DATA_BASE;
    let off = streamStart;
    core.kvM = [bytes[off], bytes[off + 1], bytes[off + 2]];
    off += 4;
    let kvStack;
    [kvStack, off] = unpackWeights(bytes, off, 2 * KV * (1 + HISTORY) * D);
    // kvStack has shape (2*KV, 3, D); split along axis 1 into 3 x (2*KV, D)
    core.kvW = [
      new Int8Array(2 * KV * D),
      new Int8Array(2 * KV * D),
      new Int8Array(2 * KV * D),
    ];
    for (let row = 0; row < 2 * KV; row++) {
      const dstBase = row * D;
      for (let j = 0; j < 1 + HISTORY; j++) {
        const srcBase = (row * (1 + HISTORY) + j) * D;
        core.kvW[j].set(kvStack.subarray(srcBase, srcBase + D), dstBase);
      }
    }
    core.regionBytes.kv = off - streamStart;
    [core.prelude, off] = unpackDense(off);
    core.regionBytes.stream = off - streamStart;

    // 4. LOOP_PARAM_BASE: 4 x 0x400
    for (let r = 0; r < LOOPS; r++) {
      const lpStart = LOOP_PARAM_BASE - DATA_BASE + r * LOOP_PARAM_STRIDE;
      let loff = lpStart;
      let b0, b1, rb;
      [b0, loff] = unpackI16(bytes, loff, D);
      const ct = new Uint8Array(HEADS);
      for (let i = 0; i < HEADS; i++) ct[i] = bytes[loff + i];
      loff += HEADS;
      [b1, loff] = unpackI16(bytes, loff, D);
      [rb, loff] = unpackI16(bytes, loff, EXPERTS);
      core.coreBias.push([b0, b1]);
      core.coreTemp.push(ct);
      core.routerBias.push(rb);
      if (r === 0) core.regionBytes.loopParam = loff - lpStart;
    }

    // 5. CORE_MAT_BASE: core_attn (q/o) + core_router + core_halt
    const cmStart = CORE_MAT_BASE - DATA_BASE;
    off = cmStart;
    core.coreQs = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.coreQ, off] = unpackWeights(bytes, off, KV * D);
    core.coreOs = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.coreO, off] = unpackWeights(bytes, off, D * KV);
    core.routerS = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.routerW, off] = unpackWeights(bytes, off, EXPERTS * D);
    core.haltS = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.haltW, off] = unpackWeights(bytes, off, D);
    let hb;
    [hb, off] = unpackI16(bytes, off, 1);
    core.haltB = hb[0];
    core.regionBytes.coreMat = off - cmStart;

    // 5b. UI_BASE: 512 bytes of NUL-terminated ASCII strings
    const uiStart = UI_BASE - DATA_BASE;
    core.uiBytes = bytes.slice(uiStart, uiStart + UI_SIZE);

    // 6. CODA_BASE: Coda dense + copy + out
    const cdStart = CODA_BASE - DATA_BASE;
    off = cdStart;
    [core.coda, off] = unpackDense(off);
    core.copyS = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.copyW, off] = unpackWeights(bytes, off, KV * D);
    core.copyTemp = [bytes[off], bytes[off + 1]];
    off += 2;
    let cm;
    [cm, off] = unpackI16(bytes, off, 4);
    core.copyBias = cm[0];
    core.match[0] = cm[1];
    core.match[1] = cm[2];
    core.match[2] = cm[3];
    core.outS = [bytes[off], bytes[off + 1]];
    off += 2;
    [core.outW, off] = unpackWeights(bytes, off, VOCAB * D);
    core.regionBytes.coda = off - cdStart;

    // 7. EXPERT_BASE: 14 x 0x8010
    for (let e = 0; e < EXPERTS; e++) {
      const eStart = EXPERT_BASE - DATA_BASE + e * EXPERT_STRIDE;
      let eoff = eStart;
      const us = [bytes[eoff], bytes[eoff + 1]];
      eoff += 2;
      let up, down;
      [up, eoff] = unpackWeights(bytes, eoff, FF * D);
      const ds = [bytes[eoff], bytes[eoff + 1]];
      eoff += 2;
      [down, eoff] = unpackWeights(bytes, eoff, D * FF);
      core.experts.push({ up, us, down, ds });
      if (e === 0) core.regionBytes.expert = eoff - eStart;
    }

    core.reset();
    return core;
  }

  readUiBytes(offset) {
    let end = offset;
    while (end < this.uiBytes.length && this.uiBytes[end] !== 0) end++;
    return this.uiBytes.subarray(offset, end);
  }

  reset() {
    this.n = 0;
    this.k.fill(0);
    this.v.fill(0);
    this.ids.fill(-1);
    this.typed.fill(0);
    this.prev0.fill(0);
    this.prev1.fill(0);
    this.turnStart = 0;
    this.typing = false;
    this.lfsr = 0xACE1;
    this.rw = [0, 0, 0, 0];
    this.lastLoops = LOOPS;
    this.lastExperts = [];
    this.lastHaltScores = [];
  }

  stirLfsr(steps = 1) {
    let l = this.lfsr;
    for (let s = 0; s < steps; s++) {
      l = (l >>> 1) ^ ((l & 1) ? 0xB400 : 0);
    }
    this.lfsr = l;
  }

  _norm(x, out) {
    let sumSq = 0;
    for (let i = 0; i < D; i++) {
      const xi = clamp(x[i], -32768, 32767);
      sumSq += xi * xi;
    }
    if (sumSq === 0) {
      out.fill(0);
      return;
    }
    const bl = bitLength(sumSq);
    const e = bl > 7 ? ((bl - 7) >> 1) : 0;
    const idx = Math.floor(sumSq / POW2[2 * e]);
    const r = RSQRT[idx];
    const shift = 10 + e;
    for (let i = 0; i < D; i++) {
      const xi = clamp(x[i], -32768, 32767);
      out[i] = clamp(mulScalar(xi, r, shift), -127, 127);
    }
  }

  _attn(x, count, biasA, temp, qW, qS, oW, oS) {
    const tmpD = this._tmpD;
    const h = this._h;
    const tmpKV = this._tmpKV;
    const q = this._q;
    const a = this._a;
    const scores = this._attnScores;
    const weights = this._attnWeights;
    const kBuf = this.k;
    const vBuf = this.v;
    const n = this.n;
    const turnCount = n - this.turnStart + 1;

    for (let i = 0; i < D; i++) tmpD[i] = x[i] + biasA[i];
    this._norm(tmpD, h);

    matVecTernary(qW, h, KV, D, tmpKV);
    for (let i = 0; i < KV; i++) q[i] = clamp(mulScalar(tmpKV[i], qS[0], qS[1]), -7, 7);

    for (let hd = 0; hd < HEADS; hd++) {
      const hOff = hd * HD;
      const m = hd >= 2 ? (turnCount < count ? turnCount : count) : count;
      const th = temp[hd];
      const pen = HEAD_RECENCY_PENALTY[hd];

      let maxS = -0x7fffffff;
      for (let d = 0; d < m; d++) {
        const slot = (n - d) % CTX;
        const kBase = slot * KV + hOff;
        let dot = 0;
        for (let c = 0; c < HD; c++) dot += kBuf[kBase + c] * q[hOff + c];
        const s = mulScalar(dot, th, 7) - d * pen;
        scores[d] = s;
        if (s > maxS) maxS = s;
      }

      let den = 0;
      for (let d = 0; d < m; d++) {
        const diff = maxS - scores[d];
        const w = EXP[diff < 255 ? diff : 255];
        weights[d] = w;
        den += w;
      }
      const halfDen = Math.floor(den / 2);

      for (let c = 0; c < HD; c++) {
        let num = 0;
        for (let d = 0; d < m; d++) {
          const slot = (n - d) % CTX;
          num += weights[d] * vBuf[slot * KV + hOff + c];
        }
        const mag = Math.floor((Math.abs(num) * 8 + halfDen) / den);
        a[hOff + c] = num < 0 ? -mag : (num > 0 ? mag : 0);
      }
    }

    matVecTernary(oW, a, D, KV, tmpD);
    for (let i = 0; i < D; i++) x[i] = clamp(x[i] + mulScalar(tmpD[i], oS[0], oS[1]), -32768, 32767);
  }

  _ffn(x, biasF, upW, upS, downW, downS) {
    const tmpD = this._tmpD;
    const h = this._h;
    const tmpFF = this._tmpFF;
    const f = this._f;

    for (let i = 0; i < D; i++) tmpD[i] = x[i] + biasF[i];
    this._norm(tmpD, h);

    matVecTernary(upW, h, FF, D, tmpFF);
    for (let i = 0; i < FF; i++) f[i] = clamp(mulScalar(tmpFF[i], upS[0], upS[1]), 0, 127);

    matVecTernary(downW, f, D, FF, tmpD);
    for (let i = 0; i < D; i++) x[i] = clamp(x[i] + mulScalar(tmpD[i], downS[0], downS[1]), -32768, 32767);
  }

  _dense(x, blk, count) {
    this._attn(x, count, blk.bias0, blk.temp, blk.q, blk.qs, blk.o, blk.os);
    this._ffn(x, blk.bias1, blk.up, blk.us, blk.down, blk.ds);
  }

  step(token, think = true, adaptive = false, allowHalt = true) {
    const n = this.n;
    const slot = n % CTX;
    if (token === USER) {
      this.turnStart = n;
      this.typing = true;
    }
    if (token === DOC) {
      this.typing = false;
    }
    this.ids[slot] = token;
    this.typed[slot] = this.typing ? 1 : 0;

    const x = this._x;
    const embBase = token * D;
    for (let i = 0; i < D; i++) x[i] = this.embed[embBase + i] * 8;

    const e = this._h;
    this._norm(x, e);

    // Shared KV projection from current + 2 previous normalized embeddings
    const kvAcc = this._kvAcc;
    const kvTmp = this._kvTmp;
    kvAcc.fill(0);
    const histInputs = [e, this.prev0, this.prev1];
    for (let j = 0; j < 1 + HISTORY; j++) {
      matVecTernary(this.kvW[j], histInputs[j], 2 * KV, D, kvTmp);
      const mj = this.kvM[j];
      for (let i = 0; i < 2 * KV; i++) kvAcc[i] += kvTmp[i] * mj;
    }
    // Rotate prev1 <- prev0 <- e (copy values before next _norm overwrites _h)
    this.prev1.set(this.prev0);
    this.prev0.set(e);

    const kOff = slot * KV;
    for (let i = 0; i < KV; i++) {
      this.k[kOff + i] = clamp((kvAcc[i] + 4096) >> 13, -7, 7);
      this.v[kOff + i] = clamp((kvAcc[KV + i] + 4096) >> 13, -7, 7);
    }

    if (!think) {
      this.n = n + 1;
      this.lastLoops = 0;
      this.lastExperts = [];
      this.lastHaltScores = [];
      return null;
    }

    const count = n + 1 < CTX ? n + 1 : CTX;

    // Prelude
    this._dense(x, this.prelude, count);
    this._x0.set(x);

    // Looped Core (Top-1 Sparse MoE + x0 >> 1 injection + optional early exit)
    const expertsUsed = [];
    const haltScores = [];
    let loopsUsed = LOOPS;
    const tmpD = this._tmpD;
    const h = this._h;
    const rTmp = this._routerTmp;
    const tmpFF = this._tmpFF;
    const f = this._f;

    for (let r = 0; r < LOOPS; r++) {
      if (r >= 1) {
        for (let i = 0; i < D; i++) x[i] = clamp(x[i] + (this._x0[i] >> 1), -32768, 32767);
      }
      this._attn(x, count, this.coreBias[r][0], this.coreTemp[r], this.coreQ, this.coreQs, this.coreO, this.coreOs);

      for (let i = 0; i < D; i++) tmpD[i] = x[i] + this.coreBias[r][1][i];
      this._norm(tmpD, h);

      matVecTernary(this.routerW, h, EXPERTS, D, rTmp);
      const rb = this.routerBias[r];
      let bestExp = 0;
      let bestR = -0x7fffffff;
      for (let exi = 0; exi < EXPERTS; exi++) {
        const rs = mulScalar(rTmp[exi], this.routerS[0], this.routerS[1]) + rb[exi];
        if (rs > bestR) {
          bestR = rs;
          bestExp = exi;
        }
      }
      expertsUsed.push(bestExp);

      const ex = this.experts[bestExp];
      matVecTernary(ex.up, h, FF, D, tmpFF);
      for (let i = 0; i < FF; i++) f[i] = clamp(mulScalar(tmpFF[i], ex.us[0], ex.us[1]), 0, 127);
      matVecTernary(ex.down, f, D, FF, tmpD);
      for (let i = 0; i < D; i++) x[i] = clamp(x[i] + mulScalar(tmpD[i], ex.ds[0], ex.ds[1]), -32768, 32767);

      if (adaptive && allowHalt && r < LOOPS - 1) {
        this._norm(x, h);
        matVecTernary(this.haltW, h, 1, D, this._haltTmp);
        const hScore = mulScalar(this._haltTmp[0], this.haltS[0], this.haltS[1]) + this.haltB;
        haltScores.push(hScore);
        if (hScore > 0) {
          loopsUsed = r + 1;
          break;
        }
      }
    }

    this.lastLoops = loopsUsed;
    this.lastExperts = expertsUsed;
    this.lastHaltScores = haltScores;

    // Coda + Out head + Copy pointer
    this._dense(x, this.coda, count);
    this._norm(x, h);

    const logits = this._logits;
    matVecTernary(this.outW, h, VOCAB, D, logits);
    for (let i = 0; i < VOCAB; i++) logits[i] = mulScalar(logits[i], this.outS[0], this.outS[1]);

    const cqRaw = this._tmpKV;
    const cq = this._q;
    matVecTernary(this.copyW, h, KV, D, cqRaw);
    for (let i = 0; i < KV; i++) cq[i] = clamp(mulScalar(cqRaw[i], this.copyS[0], this.copyS[1]), -7, 7);

    // Collect copy candidates in exact hardware order (oldest first: d = count-1 .. 0)
    const copyTokens = [];
    const copyScores = [];
    const copyDists = [];
    const m0 = this.match[0];
    const m1 = this.match[1];
    const m2 = this.match[2];
    const now0 = this.ids[n % CTX];
    const now1 = n >= 1 ? this.ids[(n - 1) % CTX] : -1;
    const now2 = n >= 2 ? this.ids[(n - 2) % CTX] : -1;

    for (let d = count - 1; d >= 0; d--) {
      const cSlot = (n - d) % CTX;
      if (!this.typed[cSlot]) continue;
      const kBase = cSlot * KV;
      let dot = 0;
      for (let c = 0; c < KV; c++) dot += this.k[kBase + c] * cq[c];
      let s = mulScalar(dot, this.copyTemp[0], this.copyTemp[1]) + this.copyBias - d;

      const b0 = d + 1 < count ? this.ids[(n - d - 1) % CTX] : -2;
      if (b0 === now0) {
        s += m0;
        const b1 = d + 2 < count ? this.ids[(n - d - 2) % CTX] : -2;
        if (b1 === now1) {
          s += m1;
          const b2 = d + 3 < count ? this.ids[(n - d - 3) % CTX] : -2;
          if (b2 === now2) {
            s += m2;
          }
        }
      }
      copyTokens.push(this.ids[cSlot]);
      copyScores.push(s);
      copyDists.push(d);
    }

    this.n = n + 1;

    const flashBytesRead =
      this.regionBytes.embed +
      this.regionBytes.stream +
      loopsUsed * (this.regionBytes.loopParam + this.regionBytes.coreMat + this.regionBytes.expert) +
      this.regionBytes.coda;

    // Calibrated against live TinyFPGA BX silicon: 43.1 ms @ 2.49 loops, 53.7 ms @ 4.0 loops
    const estFpgaMs = 25.0 + 7.2 * loopsUsed;

    return {
      copyTokens,
      copyScores,
      copyDists,
      logits,
      loops: loopsUsed,
      experts: expertsUsed,
      haltScores,
      kvUsed: this.n < CTX ? this.n : CTX,
      kvTotal: this.n,
      flashBytesRead,
      estFpgaMs,
    };
  }

  pick(cands, jitter, noRepeat = false) {
    const { copyTokens, copyScores, copyDists, logits } = cands;
    const nCopy = copyTokens.length;
    let best = -0x3fffffff;
    let choice = 0;
    let source = "vocab";
    let copyDist = -1;

    if (!jitter) {
      for (let i = 0; i < nCopy; i++) {
        const s = copyScores[i];
        if (s > best) {
          best = s;
          choice = copyTokens[i];
          source = "copy";
          copyDist = copyDists[i];
        }
      }
      for (let t = 0; t < VOCAB; t++) {
        const s = logits[t];
        if (s > best) {
          best = s;
          choice = t;
          source = "vocab";
          copyDist = -1;
        }
      }
    } else {
      let lfsr = this.lfsr;
      const rw = this.rw;
      for (let i = 0; i < nCopy; i++) {
        let noise = ((lfsr & 127) * jitter) >> 7;
        if (noRepeat) noise <<= 2;
        const s = copyScores[i] + noise;
        lfsr = (lfsr >>> 1) ^ ((lfsr & 1) ? 0xB400 : 0);
        if (s > best) {
          best = s;
          choice = copyTokens[i];
          source = "copy";
          copyDist = copyDists[i];
        }
      }
      for (let t = 0; t < VOCAB; t++) {
        let noise = ((lfsr & 127) * jitter) >> 7;
        if (noRepeat) noise <<= 2;
        let s = logits[t] + noise;
        lfsr = (lfsr >>> 1) ^ ((lfsr & 1) ? 0xB400 : 0);
        if (noRepeat && t !== 0 && (t === rw[0] || t === rw[1] || t === rw[2] || t === rw[3])) {
          s -= 1024;
        }
        if (s > best) {
          best = s;
          choice = t;
          source = "vocab";
          copyDist = -1;
        }
      }
      this.lfsr = lfsr;
      if (noRepeat) {
        this.rw = [choice, rw[0], rw[1], rw[2]];
      }
    }

    return {
      token: choice,
      source,
      copyDist,
      score: best,
      loops: cands.loops,
      experts: cands.experts,
      haltScores: cands.haltScores,
      kvUsed: cands.kvUsed,
      kvTotal: cands.kvTotal,
      rw: [...this.rw],
      lfsr: this.lfsr,
      flashBytesRead: cands.flashBytesRead,
      estFpgaMs: cands.estFpgaMs,
    };
  }

  tokenLabel(tok) {
    if (tok < SPECIALS) return SPECIAL_NAMES[tok] || `<${tok}>`;
    return this.vocabPieces[tok] || "";
  }
}
