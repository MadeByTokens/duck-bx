// Bit-exact port of rtl/duck_terminal.v and rtl/duck_mood_led.v.
// Handles UI_BASE string formatting, ANSI/backspace/normalizer, on-chip greedy
// longest-match flash tokenization, slash commands, performance review stats, and eye LED.

import {
  BOS,
  DOC,
  MOOD_BY_TOK,
  MOOD_FACES,
  MOOD_NAMES,
  SPECIALS,
  SPECIAL_NAMES,
  USER,
  VOCAB,
} from "./duck_core.js";

export const LIMIT = 40;
export const T_GREET = 3;
export const T_BYE = 4;
export const T_THANKS = 7;
export const T_COMPL = 8;
export const T_AHA = 46;

export const UI_OFF = {
  BANNER: 0x028,
  PROMPT: 0x050,
  CRLF_PR: 0x054,
  CTRLC: 0x05A,
  BS: 0x062,
  RESET: 0x068,
  FULL: 0x080,
  ADAPT: 0x098,
  N0: 0x0B0,
  N1: 0x0C0,
  N2: 0x0D0,
  BOOT: 0x0E0,
  CRLF: 0x0F0,
  NUDGE: 0x0F4,
  HELP: 0x108,
  STATS: 0x138,
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function formatUiString(core, off, qCount = 0, bCount = 0) {
  const bytes = core.readUiBytes(off);
  const qTens = Math.floor(qCount / 10);
  const qOnes = qCount % 10;
  const bTens = Math.floor(bCount / 10);
  const bOnes = bCount % 10;
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    if (b === 0x01) { if (qTens !== 0) out += String(qTens); }
    else if (b === 0x02) out += String(qOnes);
    else if (b === 0x03) { if (!(qTens === 0 && qOnes === 1)) out += "s"; }
    else if (b === 0x04) { if (bTens !== 0) out += String(bTens); }
    else if (b === 0x05) out += String(bOnes);
    else if (b === 0x06) { if (!(bTens === 0 && bOnes === 1)) out += "s"; }
    else out += String.fromCharCode(b);
  }
  return out;
}

// Match rtl/duck_terminal.v S_IDLE ANSI filter + Backspace + 126-byte line buffer
export function preprocessRawLine(raw) {
  let escState = 0;
  const buf = [];
  for (let i = 0; i < raw.length; i++) {
    const ch = raw.charCodeAt(i);
    if (ch === 0x0D || ch === 0x0A) continue;
    if (escState === 1) {
      if (ch === 0x5B || ch === 0x4F) escState = 2;
      else if (ch >= 0x40 && ch <= 0x7E) escState = 0;
    } else if (escState === 2) {
      if (ch >= 0x40 && ch <= 0x7E) escState = 0;
    } else if (ch === 0x1B) {
      escState = 1;
    } else if (ch === 0x08 || ch === 0x7F) {
      if (buf.length > 0) buf.pop();
    } else if (ch >= 0x20 && ch <= 0x7E) {
      if (buf.length < 126) buf.push(ch);
    }
  }
  return String.fromCharCode(...buf);
}

// Match rtl/duck_terminal.v S_NORM_INIT / S_NORM_R / S_NORM_W
export function normalizeLine(line) {
  const out = [];
  let prevSp = false;
  for (let i = 0; i < line.length; i++) {
    let ch = line.charCodeAt(i);
    if (ch >= 0x41 && ch <= 0x5A) ch |= 0x20;
    const keep =
      ch === 0x20 || ch === 0x21 || ch === 0x22 ||
      (ch >= 0x27 && ch <= 0x29) ||
      (ch >= 0x2B && ch <= 0x3F) ||
      ch === 0x5F ||
      (ch >= 0x61 && ch <= 0x7A);
    if (!keep) continue;
    if (ch === 0x20) {
      if (out.length > 0 && !prevSp) {
        out.push(0x20);
        prevSp = true;
      }
    } else {
      out.push(ch);
      prevSp = false;
    }
  }
  if (prevSp) out.pop();
  if (out.length === 0) return "";
  return " " + String.fromCharCode(...out);
}

// Exact greedy longest-match scan over VOCAB_BASE tokens 48..767 (max 96 tokens)
export function tokenizeFlash(core, normStr) {
  const out = [];
  const totalLen = normStr.length;
  let pos = 0;
  while (pos < totalLen && out.length < 96) {
    const remLen = totalLen - pos;
    let bestLen = 0;
    let bestTok = SPECIALS;
    for (let tok = SPECIALS; tok < VOCAB; tok++) {
      const piece = core.vocabPieces[tok];
      const pLen = piece.length;
      if (pLen === 0 || pLen > remLen || pLen <= bestLen) continue;
      let ok = true;
      for (let j = 0; j < pLen; j++) {
        if (normStr.charCodeAt(pos + j) !== piece.charCodeAt(j)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        bestLen = pLen;
        bestTok = tok;
      }
    }
    out.push(bestTok);
    pos += bestLen === 0 ? 1 : bestLen;
  }
  return out;
}

// Exact port of rtl/duck_mood_led.v returning normalized LED brightness [0, 1]
export function evalMoodLed(mood, thinking, elapsedMs) {
  const t = Math.floor(elapsedMs * 16000) >>> 0; // 16 MHz cycle counter
  if (thinking) {
    return ((t >>> 19) & 1) ? 1.0 : 0.08;
  }
  const step = (t >>> 21) & 0xF;
  switch (mood) {
    case 1: // SKEPTICAL: double eyebrow blink
      return (step === 0 || step === 2) ? 1.0 : 0.04;
    case 2: // SMUG: quick celebratory bursts
      return (((t >>> 20) & 1) && !((t >>> 23) & 1)) ? 1.0 : 0.04;
    case 3: // ALERT: urgent glare
      return !(step === 3 || step === 4 || step === 9) ? 1.0 : 0.06;
    case 4: { // WAITING: slow dim breathing PWM
      const ramp = ((t >>> 25) & 1) ? (~(t >>> 17) & 0xFF) : ((t >>> 17) & 0xFF);
      return 0.04 + (ramp / 255) * 0.32;
    }
    default: // DEADPAN: single calm blip
      return step === 0 ? 1.0 : 0.04;
  }
}

export class DuckTerminal {
  constructor(core) {
    this.core = core;
    this.interactiveStir = false;
    this.resetAll();
  }

  resetAll() {
    this.core.reset();
    this.adaptive = true;
    this.jitterCfg = 1;
    this.qCount = 0;
    this.bCount = 0;
    this.mood = 0;
    this.booted = false;
  }

  getBanner() {
    return formatUiString(this.core, UI_OFF.BANNER, this.qCount, this.bCount);
  }

  triggerNudge() {
    this.mood = 4; // WAITING
    return formatUiString(this.core, UI_OFF.NUDGE, this.qCount, this.bCount);
  }

  _stripTrailPrompt(s) {
    return s.replace(/\r\n> $/, "").replace(/> $/, "");
  }

  _handleSlash(line) {
    if (line.length < 2) {
      return {
        kind: "slash",
        cmd: "/help",
        text: this._stripTrailPrompt(formatUiString(this.core, UI_OFF.HELP, this.qCount, this.bCount)),
      };
    }
    const c = line[1].toLowerCase();
    if (c === "r") {
      this.core.reset();
      this.qCount = 0;
      this.bCount = 0;
      return {
        kind: "slash",
        cmd: "/reset",
        text: this._stripTrailPrompt(formatUiString(this.core, UI_OFF.RESET, this.qCount, this.bCount)),
      };
    }
    if (c === "f") {
      this.adaptive = false;
      return {
        kind: "slash",
        cmd: "/full",
        text: this._stripTrailPrompt(formatUiString(this.core, UI_OFF.FULL, this.qCount, this.bCount)),
      };
    }
    if (c === "a") {
      this.adaptive = true;
      return {
        kind: "slash",
        cmd: "/adapt",
        text: this._stripTrailPrompt(formatUiString(this.core, UI_OFF.ADAPT, this.qCount, this.bCount)),
      };
    }
    if (c === "b") {
      this.booted = true;
      return {
        kind: "boot",
        cmd: "/boot",
        text: formatUiString(this.core, UI_OFF.BOOT, this.qCount, this.bCount).trimEnd(),
      };
    }
    if (c === "n") {
      for (let i = 2; i < line.length; i++) {
        const ch = line[i];
        if (ch === "0" || ch === "1" || ch === "2") {
          this.jitterCfg = Number(ch);
          break;
        }
      }
      const off = this.jitterCfg === 0 ? UI_OFF.N0 : this.jitterCfg === 1 ? UI_OFF.N1 : UI_OFF.N2;
      return {
        kind: "slash",
        cmd: `/noise ${this.jitterCfg}`,
        text: this._stripTrailPrompt(formatUiString(this.core, off, this.qCount, this.bCount)),
      };
    }
    return {
      kind: "slash",
      cmd: "/help",
      text: this._stripTrailPrompt(formatUiString(this.core, UI_OFF.HELP, this.qCount, this.bCount)),
    };
  }

  _applyReaction(tok) {
    this.mood = tok < 64 ? MOOD_BY_TOK[tok] : 0;
    const wasBye = tok === T_BYE;
    if (tok === T_AHA && this.bCount < 99) this.bCount += 1;
    if (
      tok !== BOS && tok !== T_GREET && tok !== T_BYE &&
      tok !== T_THANKS && tok !== T_COMPL && tok !== T_AHA
    ) {
      if (this.qCount < 99) this.qCount += 1;
    }
    return {
      mood: this.mood,
      moodName: MOOD_NAMES[this.mood],
      face: MOOD_FACES[this.mood],
      faceStr: formatUiString(this.core, this.mood * 8, this.qCount, this.bCount),
      reactionName: SPECIAL_NAMES[tok] || `<${tok}>`,
      wasBye,
    };
  }

  runLineSync(rawLine) {
    const clean = preprocessRawLine(rawLine);
    if (clean.length === 0) return { kind: "empty", face: "", text: "", stats: "", tokens: [] };
    if (clean[0] === "/") return this._handleSlash(clean);

    const norm = normalizeLine(clean);
    if (!norm) return { kind: "empty", face: "", text: "", stats: "", tokens: [] };

    const userToks = tokenizeFlash(this.core, norm);
    this.core.step(BOS, false);
    this.core.step(USER, false);
    for (let i = 0; i < userToks.length; i++) {
      this.core.step(userToks[i], false);
    }

    let cands = this.core.step(DOC, true, this.adaptive, false);
    let said = 0;
    let printedAny = false;
    let faceStr = "";
    let reaction = null;
    let text = "";
    const tokens = [];
    let totalFlashBytes = this.core.regionBytes.kv * (userToks.length + 2);
    let totalFpgaMs = 1.5 * (userToks.length + 2);

    while (true) {
      const jit = said === 0 ? 0 : 64 * this.jitterCfg;
      const noRep = said === 1 && this.jitterCfg !== 0;
      const picked = this.core.pick(cands, jit, noRep);
      totalFlashBytes += picked.flashBytesRead;
      totalFpgaMs += picked.estFpgaMs;

      if (said === 0) {
        reaction = this._applyReaction(picked.token);
        faceStr = reaction.faceStr;
        tokens.push({ ...picked, piece: reaction.reactionName, isReaction: true });
      } else if (picked.token === BOS || said === LIMIT) {
        tokens.push({ ...picked, piece: "<bos>", isEnd: true });
        break;
      } else if (picked.token >= SPECIALS) {
        const piece = this.core.vocabPieces[picked.token];
        let emit = piece;
        if (!printedAny) {
          emit = piece.replace(/^ +/, "");
          if (emit.length > 0) printedAny = true;
        }
        text += emit;
        tokens.push({ ...picked, piece, emit, isReaction: false });
      } else {
        tokens.push({ ...picked, piece: this.core.tokenLabel(picked.token), emit: "", isReaction: false });
      }

      if (picked.token === BOS || said === LIMIT) break;
      said += 1;
      cands = this.core.step(picked.token, true, this.adaptive, said >= 2);
    }

    const stats = reaction && reaction.wasBye
      ? this._stripTrailPrompt(formatUiString(this.core, UI_OFF.STATS, this.qCount, this.bCount)).trim()
      : "";

    return {
      kind: "reply",
      norm,
      userToks,
      reaction,
      faceStr,
      text,
      stats,
      tokens,
      totalFlashBytes,
      totalFpgaMs,
    };
  }

  async runLineAsync(rawLine, { pace = true, signal = null, callbacks = {} } = {}) {
    const clean = preprocessRawLine(rawLine);
    if (clean.length === 0) return { kind: "empty" };
    if (clean[0] === "/") {
      const res = this._handleSlash(clean);
      if (res.kind === "boot" && callbacks.onBoot) callbacks.onBoot(res);
      else if (callbacks.onStatus) callbacks.onStatus(res);
      return res;
    }

    const norm = normalizeLine(clean);
    if (!norm) return { kind: "empty" };

    const tStart = performance.now();
    const userToks = tokenizeFlash(this.core, norm);
    if (callbacks.onUserTokens) {
      callbacks.onUserTokens({
        norm,
        userToks,
        labels: userToks.map((t) => this.core.tokenLabel(t)),
      });
    }

    this.core.step(BOS, false);
    this.core.step(USER, false);
    for (let i = 0; i < userToks.length; i++) {
      this.core.step(userToks[i], false);
    }

    let cands = this.core.step(DOC, true, this.adaptive, false);
    let said = 0;
    let printedAny = false;
    let faceStr = "";
    let reaction = null;
    let text = "";
    const tokens = [];
    let totalFlashBytes = this.core.regionBytes.kv * (userToks.length + 2);
    let totalFpgaMs = 1.5 * (userToks.length + 2);

    while (true) {
      if (signal && signal.aborted) {
        return { kind: "aborted", tokens };
      }
      const jit = said === 0 ? 0 : 64 * this.jitterCfg;
      const noRep = said === 1 && this.jitterCfg !== 0;
      const picked = this.core.pick(cands, jit, noRep);
      totalFlashBytes += picked.flashBytesRead;
      totalFpgaMs += picked.estFpgaMs;

      if (pace) {
        await sleep(Math.round(picked.estFpgaMs));
      } else if (said % 2 === 1) {
        await sleep(0);
      }

      if (said === 0) {
        reaction = this._applyReaction(picked.token);
        faceStr = reaction.faceStr;
        const entry = { ...picked, piece: reaction.reactionName, isReaction: true };
        tokens.push(entry);
        if (callbacks.onReaction) callbacks.onReaction({ reaction, token: entry });
      } else if (picked.token === BOS || said === LIMIT) {
        const entry = { ...picked, piece: "<bos>", isEnd: true };
        tokens.push(entry);
        if (callbacks.onToken) callbacks.onToken(entry);
        break;
      } else if (picked.token >= SPECIALS) {
        const piece = this.core.vocabPieces[picked.token];
        let emit = piece;
        if (!printedAny) {
          emit = piece.replace(/^ +/, "");
          if (emit.length > 0) printedAny = true;
        }
        text += emit;
        const entry = { ...picked, piece, emit, isReaction: false };
        tokens.push(entry);
        if (callbacks.onToken) callbacks.onToken(entry);
        if (emit && callbacks.onText) callbacks.onText(emit);
      } else {
        const entry = { ...picked, piece: this.core.tokenLabel(picked.token), emit: "", isReaction: false };
        tokens.push(entry);
        if (callbacks.onToken) callbacks.onToken(entry);
      }

      if (picked.token === BOS || said === LIMIT) break;
      said += 1;
      cands = this.core.step(picked.token, true, this.adaptive, said >= 2);
    }

    const stats = reaction && reaction.wasBye
      ? this._stripTrailPrompt(formatUiString(this.core, UI_OFF.STATS, this.qCount, this.bCount)).trim()
      : "";
    const wallMs = performance.now() - tStart;
    const result = {
      kind: "reply",
      norm,
      userToks,
      reaction,
      faceStr,
      text,
      stats,
      tokens,
      totalFlashBytes,
      totalFpgaMs,
      wallMs,
    };
    if (callbacks.onComplete) callbacks.onComplete(result);
    return result;
  }
}
