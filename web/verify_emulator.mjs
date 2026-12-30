// Bit-exact verification suite for the Duck BX browser emulator (Node.js ES module).
// Checks:
//   1. 256/256 EXP, 256/256 RSQRT, 64/64 MOODS vs rtl/duck_*.hex
//   2. 600/600 tokens, loop counts, AND exact MoE expert routes vs release/duck_expected.txt
//   3. 7/7 standalone ASCII console turns + [4 questions asked. 1 bug found. By you.]
//   4. 5/5 distinct anti-repetition replies to repeated "help" at /noise 1

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DuckCore, EXP, MOOD_BY_TOK, RSQRT } from "./duck_core.js";
import { DuckTerminal } from "./duck_terminal.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function readHex(rel) {
  return fs
    .readFileSync(path.join(ROOT, rel), "utf8")
    .trim()
    .split(/\s+/)
    .map((h) => parseInt(h, 16));
}

function assert(cond, msg) {
  if (!cond) {
    console.error(`FAIL: ${msg}`);
    process.exit(1);
  }
}

// 1. LUTs & Moods
const expHex = readHex("rtl/duck_exp.hex");
const rsqHex = readHex("rtl/duck_rsqrt.hex");
const moodHex = readHex("rtl/duck_moods.hex");
assert(expHex.length === 256, `exp hex len ${expHex.length}`);
assert(rsqHex.length === 256, `rsq hex len ${rsqHex.length}`);
assert(moodHex.length === 64, `mood hex len ${moodHex.length}`);
for (let i = 0; i < 256; i++) {
  assert(EXP[i] === expHex[i], `EXP[${i}] got ${EXP[i]} want ${expHex[i]}`);
  assert(RSQRT[i] === rsqHex[i], `RSQRT[${i}] got ${RSQRT[i]} want ${rsqHex[i]}`);
}
for (let i = 0; i < 64; i++) {
  assert(MOOD_BY_TOK[i] === moodHex[i], `MOOD_BY_TOK[${i}] got ${MOOD_BY_TOK[i]} want ${moodHex[i]}`);
}
console.log("LUTs: 256/256 EXP, 256/256 RSQRT, 64/64 MOODS PASS");

// 2. Load exact flash image
const weightsPath = fs.existsSync(path.join(ROOT, "release/duck_weights.bin"))
  ? path.join(ROOT, "release/duck_weights.bin")
  : path.join(ROOT, "web/duck_weights.bin");
const weights = fs.readFileSync(weightsPath);
const core = DuckCore.fromImage(weights);

// 3. Binary trace verification (release/duck_expected.txt)
const expLines = fs
  .readFileSync(path.join(ROOT, "release/duck_expected.txt"), "utf8")
  .trim()
  .split(/\r?\n/);

let curAdaptive = false;
let thinks = 0;
let badTok = 0;
let badLoop = 0;
let badExp = 0;
const t0 = performance.now();

for (const line of expLines) {
  if (line.startsWith("reset ")) {
    curAdaptive = Number(line.split(/\s+/)[1]) !== 0;
    core.reset();
    continue;
  }
  const [tokS, thinkS, ahS, jitS, wantTokS, wantLoopsS, expCsv, noRepS] = line.split(/\s+/);
  const tok = Number(tokS);
  const think = Number(thinkS) !== 0;
  const allowHalt = Number(ahS) !== 0;
  const jit = Number(jitS);
  const wantTok = Number(wantTokS);
  const wantLoops = Number(wantLoopsS);
  const noRep = Number(noRepS || "0") !== 0;

  if (!think) {
    core.step(tok, false);
    continue;
  }
  const cands = core.step(tok, true, curAdaptive, allowHalt);
  const picked = core.pick(cands, 64 * jit, noRep);
  const gotExp = picked.experts.join(",");
  thinks++;
  if (picked.token !== wantTok) {
    if (badTok < 10) {
      console.error(`TOK MISMATCH #${thinks} (ad=${+curAdaptive} j=${jit} nr=${+noRep}): got=${picked.token} want=${wantTok}`);
    }
    badTok++;
  }
  if (picked.loops !== wantLoops) {
    if (badLoop < 10) {
      console.error(`LOOP MISMATCH #${thinks}: got=${picked.loops} want=${wantLoops}`);
    }
    badLoop++;
  }
  if (gotExp !== expCsv) {
    if (badExp < 10) {
      console.error(`EXPERT MISMATCH #${thinks}: got=${gotExp} want=${expCsv}`);
    }
    badExp++;
  }
}

const elapsedMs = performance.now() - t0;
console.log(
  `Binary trace: ${thinks - badTok}/${thinks} tokens, ${thinks - badLoop}/${thinks} loops, ${thinks - badExp}/${thinks} expert routes ` +
    `(${elapsedMs.toFixed(1)} ms, ${(elapsedMs / thinks).toFixed(2)} ms/tok)` +
    (badTok === 0 && badLoop === 0 && badExp === 0 ? " PASS" : " FAIL"),
);
assert(badTok === 0 && badLoop === 0 && badExp === 0 && thinks > 0, "Binary trace mismatch");

// 4. Standalone ASCII console test (exact parity with sim/duck_term_tb.cpp)
const term = new DuckTerminal(core);
assert(term.runLineSync("/reset").text === "[memory cleared]", "/reset mismatch");
assert(term.runLineSync("/noise 0").text === "[noise 0]", "/noise 0 mismatch");
assert(term.runLineSync("/adapt").text === "[adaptive depth]", "/adapt mismatch");

const turns = [
  ["  HEY   DUCK\x1b[A", "(-_-) ", "Oh good, another mystery with zero logs."],
  ["my motor contrX\x7foller $randomly resets", "(o_-) ", "When did it last work for an hour straight?"],
  ["it only happens when the motor starts spinning", "(o_-) ", 'Any timestamps for "randomly"? Or just vibes?'],
  ["...oh the motor and MCU share the same LDO", "(-_u) ", "Called it. In silence. With feathers."],
  ["my SPI display returns 0xFF every time", "(o_-) ", '"spi." All 0xFF means MISO is floating or muted.'],
  ["wait CPOL and CPHA were mode 0 instead of mode 3", "(o_-) ", "All 0x00 usually means shorted or dead MISO."],
  ["BYE", "(-_u) ", "Closing ticket. Credit belongs to the duck."],
];

for (let i = 0; i < turns.length; i++) {
  const [raw, wantFace, wantText] = turns[i];
  const r = term.runLineSync(raw);
  assert(
    r.faceStr === wantFace && r.text === wantText,
    `Turn ${i}: got ${JSON.stringify(r.faceStr + r.text)} want ${JSON.stringify(wantFace + wantText)}`,
  );
  if (i === turns.length - 1) {
    assert(r.stats === "[4 questions asked. 1 bug found. By you.]", `Perf review got ${JSON.stringify(r.stats)}`);
  }
}
console.log("ASCII console: 7/7 turns + perf review PASS");

// 5. Hardware 4-slot anti-repetition test (5x "help" at /noise 1)
assert(term.runLineSync("/reset").text === "[memory cleared]", "/reset 2 mismatch");
assert(term.runLineSync("/noise 1").text === "[noise 1]", "/noise 1 mismatch");
const seen = new Set();
for (let i = 0; i < 5; i++) {
  const r = term.runLineSync("help");
  assert(!seen.has(r.text), `Duplicate reply on help #${i + 1}: ${JSON.stringify(r.text)}`);
  seen.add(r.text);
}
console.log(`Anti-repetition: ${seen.size}/5 distinct replies PASS`);
