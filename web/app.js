// Duck BX browser emulator frontend.
// Loads the exact 689 KiB release/duck_weights.bin flash image and runs
// DuckCore + DuckTerminal bit-for-bit in client-side JavaScript.

import {
  CTX,
  DuckCore,
  EXPERTS,
  MOOD_FACES,
  MOOD_NAMES,
} from "./duck_core.js";
import { DuckTerminal, evalMoodLed } from "./duck_terminal.js";

const NUDGE_MS = 16780; // 8 * 2.097 s matching rtl/duck_terminal.v idle_cnt == 7

const els = {
  dropZone: document.getElementById("dropZone"),
  dropOverlay: document.getElementById("dropOverlay"),
  fileInput: document.getElementById("fileInput"),
  ledDot: document.getElementById("ledDot"),
  moodFace: document.getElementById("moodFace"),
  moodName: document.getElementById("moodName"),
  hwState: document.getElementById("hwState"),
  btnDepth: document.getElementById("btnDepth"),
  depthLabel: document.getElementById("depthLabel"),
  btnNoise: document.getElementById("btnNoise"),
  noiseLabel: document.getElementById("noiseLabel"),
  btnPace: document.getElementById("btnPace"),
  paceLabel: document.getElementById("paceLabel"),
  btnNudge: document.getElementById("btnNudge"),
  nudgeLabel: document.getElementById("nudgeLabel"),
  kvLabel: document.getElementById("kvLabel"),
  kvBar: document.getElementById("kvBar"),
  btnReset: document.getElementById("btnReset"),
  loadBanner: document.getElementById("loadBanner"),
  loadStatus: document.getElementById("loadStatus"),
  loadPct: document.getElementById("loadPct"),
  loadBar: document.getElementById("loadBar"),
  connDot: document.getElementById("connDot"),
  termScreen: document.getElementById("termScreen"),
  termForm: document.getElementById("termForm"),
  termInput: document.getElementById("termInput"),
  btnSend: document.getElementById("btnSend"),
  btnClearLog: document.getElementById("btnClearLog"),
  xrayPanel: document.getElementById("xrayPanel"),
  xrayBody: document.getElementById("xrayBody"),
  btnToggleXray: document.getElementById("btnToggleXray"),
  workspace: document.querySelector(".workspace"),
  rxTag: document.getElementById("rxTag"),
  userTokens: document.getElementById("userTokens"),
  replyTokens: document.getElementById("replyTokens"),
  tokInspector: document.getElementById("tokInspector"),
  expertGrid: document.getElementById("expertGrid"),
  expSummary: document.getElementById("expSummary"),
  lfsrVal: document.getElementById("lfsrVal"),
  rwSlots: document.getElementById("rwSlots"),
  mAvgLoops: document.getElementById("mAvgLoops"),
  mFlash: document.getElementById("mFlash"),
  mFpga: document.getElementById("mFpga"),
  mJs: document.getElementById("mJs"),
  mQuestions: document.getElementById("mQuestions"),
  mBugs: document.getElementById("mBugs"),
};

const state = {
  core: null,
  term: null,
  busy: false,
  pace: true,
  nudgeEnabled: true,
  nudged: false,
  nudgeTimer: null,
  asciiActive: false,
  ledEpoch: performance.now(),
  history: [],
  histIdx: -1,
  abortCtrl: null,
  // Session stats
  expertHits: new Int32Array(EXPERTS),
  totalDispatches: 0,
  totalFlashBytes: 0,
  lastFlashBytes: 0,
  totalLoops: 0,
  totalThinkToks: 0,
  lastFpgaMs: 0,
  lastJsMs: 0,
  expCells: [],
  expFills: [],
  expCnts: [],
  activeExpTimers: [],
  cursorEl: null,
};

function buildExpertGrid() {
  els.expertGrid.innerHTML = "";
  state.expCells = [];
  state.expFills = [];
  state.expCnts = [];
  for (let i = 0; i < EXPERTS; i++) {
    const cell = document.createElement("div");
    cell.className = "exp-cell";
    cell.title = `Expert E${i}`;
    const fill = document.createElement("div");
    fill.className = "exp-fill";
    const id = document.createElement("div");
    id.className = "exp-id";
    id.textContent = `E${i}`;
    const cnt = document.createElement("div");
    cnt.className = "exp-cnt";
    cnt.textContent = "0";
    cell.append(fill, id, cnt);
    els.expertGrid.appendChild(cell);
    state.expCells.push(cell);
    state.expFills.push(fill);
    state.expCnts.push(cnt);
  }
}

function appendSpan(cls, text) {
  removeCursor();
  const span = document.createElement("span");
  span.className = cls;
  span.textContent = text;
  els.termScreen.appendChild(span);
  els.termScreen.scrollTop = els.termScreen.scrollHeight;
  return span;
}

function showCursor() {
  removeCursor();
  const c = document.createElement("span");
  c.className = "t-cursor";
  els.termScreen.appendChild(c);
  state.cursorEl = c;
  els.termScreen.scrollTop = els.termScreen.scrollHeight;
}

function removeCursor() {
  if (state.cursorEl && state.cursorEl.parentNode) {
    state.cursorEl.parentNode.removeChild(state.cursorEl);
  }
  state.cursorEl = null;
}

function clearIdleNudge() {
  if (state.nudgeTimer) {
    clearTimeout(state.nudgeTimer);
    state.nudgeTimer = null;
  }
}

function armIdleNudge() {
  clearIdleNudge();
  if (!state.term || state.term.booted || !state.asciiActive || !state.nudgeEnabled || state.nudged || state.busy) {
    return;
  }
  state.nudgeTimer = setTimeout(() => {
    if (!state.term || state.term.booted || state.busy || state.nudged || !state.nudgeEnabled) return;
    state.nudged = true;
    const raw = state.term.triggerNudge().replace(/\r\n/g, "\n").replace(/\n> $/, "\n");
    appendSpan("t-nudge", raw);
    appendSpan("t-prompt", "> ");
    showCursor();
    state.ledEpoch = performance.now();
    syncHwUi();
  }, NUDGE_MS);
}

function setBusy(busy) {
  state.busy = busy;
  const locked = busy || !state.term || state.term.booted;
  els.termInput.disabled = locked;
  els.btnSend.disabled = locked;
  if (!locked) {
    els.termInput.focus();
  }
  syncHwUi();
}

function syncHwUi() {
  if (!state.term) {
    els.connDot.className = "status-dot";
    els.hwState.textContent = "No image loaded";
    return;
  }
  const { mood, adaptive, jitterCfg, booted, qCount, bCount } = state.term;
  els.moodFace.textContent = MOOD_FACES[mood] || "(-_-)";
  els.moodName.textContent = MOOD_NAMES[mood] || "deadpan";

  els.depthLabel.textContent = adaptive ? "Adaptive" : "4 Loops";
  els.btnDepth.classList.toggle("active", adaptive);
  els.noiseLabel.textContent = String(jitterCfg);
  els.btnNoise.classList.toggle("active", jitterCfg !== 0);
  els.paceLabel.textContent = state.pace ? "16 MHz" : "Instant";
  els.btnPace.classList.toggle("active", state.pace);
  els.nudgeLabel.textContent = state.nudgeEnabled ? "On" : "Off";
  els.btnNudge.classList.toggle("active", state.nudgeEnabled);

  if (booted) {
    els.connDot.className = "status-dot boot";
    els.hwState.textContent = "Bootloader (1209:2100)";
  } else if (state.busy) {
    els.connDot.className = "status-dot online";
    els.hwState.textContent = "Thinking (16 MHz)";
  } else {
    els.connDot.className = "status-dot online";
    els.hwState.textContent = "Ready · 115200 8N1";
  }

  const kvUsed = Math.min(state.core.n, CTX);
  els.kvLabel.textContent = `${kvUsed} / ${CTX}`;
  els.kvBar.style.width = `${(kvUsed / CTX) * 100}%`;

  els.lfsrVal.textContent = `LFSR 0x${state.core.lfsr.toString(16).toUpperCase().padStart(4, "0")}`;
  const rwEls = els.rwSlots.children;
  for (let i = 0; i < 4; i++) {
    const tok = state.core.rw[i];
    if (!tok) {
      rwEls[i].textContent = "—";
      rwEls[i].title = `rw${i}: empty`;
    } else {
      const lbl = state.core.tokenLabel(tok).trim() || String(tok);
      rwEls[i].textContent = lbl;
      rwEls[i].title = `rw${i}: tok ${tok} (${JSON.stringify(state.core.tokenLabel(tok))})`;
    }
  }

  els.mAvgLoops.textContent = state.totalThinkToks > 0
    ? `${(state.totalLoops / state.totalThinkToks).toFixed(2)} L`
    : "—";
  els.mFlash.textContent = `${(state.lastFlashBytes / 1024).toFixed(0)} KB / ${(state.totalFlashBytes / (1024 * 1024)).toFixed(2)} MB`;
  els.mFpga.textContent = state.lastFpgaMs > 0 ? `${state.lastFpgaMs.toFixed(0)} ms` : "—";
  els.mJs.textContent = state.lastJsMs > 0 ? `${state.lastJsMs.toFixed(1)} ms` : "—";
  els.mQuestions.textContent = String(qCount);
  els.mBugs.textContent = String(bCount);
}

function resetSessionXray() {
  state.expertHits.fill(0);
  state.totalDispatches = 0;
  state.totalFlashBytes = 0;
  state.lastFlashBytes = 0;
  state.totalLoops = 0;
  state.totalThinkToks = 0;
  state.lastFpgaMs = 0;
  state.lastJsMs = 0;
  els.rxTag.textContent = "—";
  els.userTokens.innerHTML = '<span class="muted-note">Send a message to inspect on-chip flash tokenization.</span>';
  els.replyTokens.innerHTML = '<span class="muted-note">Hover any token for ID, expert route, halt scores, and logit score.</span>';
  els.tokInspector.textContent = "No token selected.";
  refreshExpertGrid([]);
}

function refreshExpertGrid(activeExperts) {
  let maxHit = 1;
  for (let i = 0; i < EXPERTS; i++) {
    if (state.expertHits[i] > maxHit) maxHit = state.expertHits[i];
  }
  const activeSet = new Set(activeExperts);
  for (let i = 0; i < EXPERTS; i++) {
    state.expFills[i].style.height = `${(state.expertHits[i] / maxHit) * 100}%`;
    state.expCnts[i].textContent = String(state.expertHits[i]);
    if (activeSet.has(i)) {
      state.expCells[i].classList.add("active");
      clearTimeout(state.activeExpTimers[i]);
      state.activeExpTimers[i] = setTimeout(() => {
        state.expCells[i].classList.remove("active");
      }, 240);
    }
  }
  els.expSummary.textContent = `${state.totalDispatches} dispatches`;
}

function renderUserTokens({ userToks, labels }) {
  els.userTokens.innerHTML = "";
  const make = (txt, special = false, title = "") => {
    const s = document.createElement("span");
    s.className = special ? "utok utok-special" : "utok";
    s.textContent = txt;
    if (title) s.title = title;
    return s;
  };
  els.userTokens.appendChild(make("<bos>", true, "tok 0"));
  els.userTokens.appendChild(make("<user>", true, "tok 1"));
  for (let i = 0; i < userToks.length; i++) {
    els.userTokens.appendChild(make(labels[i], false, `tok ${userToks[i]}`));
  }
  els.userTokens.appendChild(make("<doc>", true, "tok 2"));
}

function renderReplyTokenChip(entry) {
  const chip = document.createElement("span");
  chip.className = `rtok rtok-l${entry.loops}${entry.isEnd ? " rtok-end" : ""}`;
  const label = entry.isReaction
    ? entry.piece
    : entry.isEnd
      ? "<bos>"
      : entry.piece;
  const txt = document.createElement("span");
  txt.textContent = label;
  chip.appendChild(txt);

  const lpill = document.createElement("span");
  lpill.className = `lpill lpill-${entry.loops}`;
  lpill.textContent = `${entry.loops}L`;
  chip.appendChild(lpill);

  if (entry.source === "copy") {
    const cp = document.createElement("span");
    cp.className = "copy-badge";
    cp.textContent = "COPY";
    chip.appendChild(cp);
  }

  const desc = () => {
    const exStr = entry.experts.map((e) => `E${e}`).join(" → ");
    const src = entry.source === "copy" ? `COPY (dist=${entry.copyDist})` : "VOCAB";
    const halt = entry.haltScores && entry.haltScores.length
      ? ` · halt=[${entry.haltScores.join(", ")}]`
      : "";
    els.tokInspector.textContent =
      `tok=${entry.token} ${JSON.stringify(entry.piece)} · ${src} · score=${entry.score} · ${entry.loops}L [${exStr}]${halt}`;
  };
  chip.addEventListener("mouseenter", desc);
  chip.addEventListener("click", desc);
  els.replyTokens.appendChild(chip);
  els.replyTokens.scrollTop = els.replyTokens.scrollHeight;
}

function recordPicked(entry) {
  for (let i = 0; i < entry.experts.length; i++) {
    state.expertHits[entry.experts[i]] += 1;
    state.totalDispatches += 1;
  }
  state.totalLoops += entry.loops;
  state.totalThinkToks += 1;
  refreshExpertGrid(entry.experts);
}

function bootVirtualBoard(resetScreen = true) {
  if (!state.term) return;
  clearIdleNudge();
  if (state.abortCtrl) {
    state.abortCtrl.abort();
    state.abortCtrl = null;
  }
  state.term.resetAll();
  state.asciiActive = true;
  state.nudged = false;
  state.ledEpoch = performance.now();
  resetSessionXray();
  if (resetScreen) {
    els.termScreen.innerHTML = "";
  } else {
    appendSpan("t-sys", "\n--- power cycle ---\n");
  }
  const banner = state.term.getBanner().replace(/\r\n/g, "\n").replace(/> $/, "");
  appendSpan("t-banner", banner);
  appendSpan("t-prompt", "> ");
  showCursor();
  setBusy(false);
  armIdleNudge();
}

async function submitLine(rawText) {
  if (!state.term || state.busy || state.term.booted) return;
  clearIdleNudge();
  state.nudged = false;
  state.asciiActive = true;

  const trimmed = rawText.replace(/\r|\n/g, "");
  if (trimmed.length > 0) {
    state.history.push(trimmed);
    if (state.history.length > 64) state.history.shift();
  }
  state.histIdx = state.history.length;

  appendSpan("t-user", `${trimmed}\n`);
  if (trimmed.length === 0) {
    appendSpan("t-prompt", "> ");
    showCursor();
    armIdleNudge();
    return;
  }

  // Stir LFSR slightly on user submit when noise > 0 (matches real-time idle stir on silicon)
  if (state.term.jitterCfg !== 0 && !trimmed.startsWith("/")) {
    const jitterSteps = ((performance.now() * 13) | 0) & 0x7F;
    state.core.stirLfsr(jitterSteps + 1);
  }

  setBusy(true);
  let replySpan = null;
  els.replyTokens.innerHTML = "";
  els.tokInspector.textContent = "Generating…";
  state.abortCtrl = new AbortController();

  try {
    const res = await state.term.runLineAsync(trimmed, {
      pace: state.pace,
      signal: state.abortCtrl.signal,
      callbacks: {
        onUserTokens: (info) => {
          renderUserTokens(info);
        },
        onReaction: ({ reaction, token }) => {
          state.ledEpoch = performance.now();
          els.rxTag.textContent = reaction.reactionName;
          recordPicked(token);
          renderReplyTokenChip(token);
          appendSpan("t-face", reaction.faceStr);
          replySpan = appendSpan("t-reply", "");
          syncHwUi();
        },
        onToken: (entry) => {
          recordPicked(entry);
          renderReplyTokenChip(entry);
          syncHwUi();
        },
        onText: (chunk) => {
          if (!replySpan) replySpan = appendSpan("t-reply", "");
          replySpan.textContent += chunk;
          els.termScreen.scrollTop = els.termScreen.scrollHeight;
        },
        onStatus: (info) => {
          if (info.cmd === "/reset") {
            resetSessionXray();
          }
          appendSpan("t-sys", `${info.text}\n`);
          els.tokInspector.textContent = `Slash command: ${info.cmd}`;
        },
        onBoot: (info) => {
          appendSpan("t-boot", `${info.text}\n`);
          appendSpan("t-sys", "[virtual board dropped to bootloader — click Power-Cycle to restart Duck BX]\n");
          els.tokInspector.textContent = "Entered virtual bootloader.";
        },
        onComplete: (done) => {
          state.lastFlashBytes = done.totalFlashBytes;
          state.totalFlashBytes += done.totalFlashBytes;
          state.lastFpgaMs = done.totalFpgaMs;
          state.lastJsMs = done.wallMs;
          appendSpan("t-reply", "\n");
          if (done.stats) {
            appendSpan("t-stats", `${done.stats}\n`);
          }
        },
      },
    });
    if (res && res.kind === "empty") {
      els.tokInspector.textContent = "No printable tokens.";
    }
  } finally {
    state.abortCtrl = null;
    if (!state.term.booted) {
      appendSpan("t-prompt", "> ");
      showCursor();
    }
    setBusy(false);
    armIdleNudge();
  }
}

function loadImageBytes(bytes, sourceLabel) {
  try {
    const core = DuckCore.fromImage(bytes);
    const term = new DuckTerminal(core);
    state.core = core;
    state.term = term;
    els.loadBanner.classList.add("hidden");
    els.hwState.textContent = `Loaded ${sourceLabel}`;
    bootVirtualBoard(true);
  } catch (err) {
    els.loadBanner.classList.remove("hidden");
    els.loadStatus.textContent = `Error: ${err.message}`;
    els.loadPct.textContent = "";
    els.loadBar.style.width = "0%";
  }
}

async function fetchWithProgress(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`${url}: HTTP ${resp.status}`);
  const total = Number(resp.headers.get("content-length")) || 704736;
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    els.loadBar.style.width = "100%";
    els.loadPct.textContent = "100%";
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const pct = Math.min(100, Math.round((received / total) * 100));
    els.loadBar.style.width = `${pct}%`;
    els.loadPct.textContent = `${pct}%`;
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

async function initWeights() {
  const candidates = ["./duck_weights.bin", "../release/duck_weights.bin"];
  let lastErr = null;
  for (const url of candidates) {
    try {
      els.loadStatus.textContent = `Fetching ${url}…`;
      const bytes = await fetchWithProgress(url);
      loadImageBytes(bytes, url);
      return;
    } catch (err) {
      lastErr = err;
    }
  }
  els.loadStatus.textContent = `Could not auto-load duck_weights.bin (${lastErr?.message || "missing"}). Drop or click "Load .bin".`;
  els.loadPct.textContent = "";
}

// 60 fps eye LED animation matching rtl/duck_mood_led.v
function ledLoop(now) {
  if (state.term && !state.term.booted) {
    const level = evalMoodLed(state.term.mood, state.busy, now - state.ledEpoch);
    els.ledDot.style.opacity = String(0.14 + level * 0.86);
    const glow = Math.round(level * 14);
    els.ledDot.style.boxShadow = `0 0 ${glow}px rgba(230, 184, 76, ${(level * 0.9).toFixed(2)})`;
  } else if (state.term && state.term.booted) {
    els.ledDot.style.opacity = "0.08";
    els.ledDot.style.boxShadow = "none";
  }
  requestAnimationFrame(ledLoop);
}

// Event bindings
els.termForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const val = els.termInput.value;
  els.termInput.value = "";
  submitLine(val);
});

els.termInput.addEventListener("keydown", (e) => {
  if (e.key === "ArrowUp") {
    if (state.history.length > 0 && state.histIdx > 0) {
      e.preventDefault();
      state.histIdx -= 1;
      els.termInput.value = state.history[state.histIdx];
    }
  } else if (e.key === "ArrowDown") {
    if (state.histIdx < state.history.length - 1) {
      e.preventDefault();
      state.histIdx += 1;
      els.termInput.value = state.history[state.histIdx];
    } else if (state.histIdx === state.history.length - 1) {
      e.preventDefault();
      state.histIdx = state.history.length;
      els.termInput.value = "";
    }
  } else if (e.ctrlKey && (e.key === "c" || e.key === "C")) {
    e.preventDefault();
    clearIdleNudge();
    els.termInput.value = "";
    appendSpan("t-sys", "^C\n");
    appendSpan("t-prompt", "> ");
    showCursor();
    armIdleNudge();
  } else {
    // Typing resets silence nudge countdown, just like S_IDLE on FPGA
    state.nudged = false;
    armIdleNudge();
  }
});

els.termScreen.addEventListener("click", () => {
  if (!els.termInput.disabled) els.termInput.focus();
});

els.btnClearLog.addEventListener("click", () => {
  els.termScreen.innerHTML = "";
  appendSpan("t-prompt", "> ");
  showCursor();
});

els.btnReset.addEventListener("click", () => bootVirtualBoard(false));

els.btnDepth.addEventListener("click", () => {
  if (!state.term || state.busy || state.term.booted) return;
  submitLine(state.term.adaptive ? "/full" : "/adapt");
});

els.btnNoise.addEventListener("click", () => {
  if (!state.term || state.busy || state.term.booted) return;
  submitLine(`/noise ${(state.term.jitterCfg + 1) % 3}`);
});

els.btnPace.addEventListener("click", () => {
  state.pace = !state.pace;
  syncHwUi();
});

els.btnNudge.addEventListener("click", () => {
  state.nudgeEnabled = !state.nudgeEnabled;
  if (state.nudgeEnabled) armIdleNudge();
  else clearIdleNudge();
  syncHwUi();
});

els.btnToggleXray.addEventListener("click", () => {
  const collapsed = els.xrayBody.classList.toggle("collapsed");
  els.workspace.classList.toggle("xray-collapsed", collapsed);
  els.btnToggleXray.textContent = collapsed ? "Expand" : "Collapse";
  els.btnToggleXray.setAttribute("aria-expanded", String(!collapsed));
});

for (const chip of document.querySelectorAll("[data-send]")) {
  chip.addEventListener("click", () => {
    const cmd = chip.getAttribute("data-send");
    if (cmd && state.term && !state.busy && !state.term.booted) {
      submitLine(cmd);
    }
  });
}

// Local file picker & drag-and-drop
els.fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = new Uint8Array(await file.arrayBuffer());
  loadImageBytes(buf, file.name);
  e.target.value = "";
});

let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth += 1;
  els.dropOverlay.hidden = false;
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) els.dropOverlay.hidden = true;
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  els.dropOverlay.hidden = true;
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const buf = new Uint8Array(await file.arrayBuffer());
  loadImageBytes(buf, file.name);
});

buildExpertGrid();
initWeights();
requestAnimationFrame(ledLoop);
