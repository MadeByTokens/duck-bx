# Duck BX — Path A: Standalone Trigram Neural Net + FSM (Future / Fallback Plan)

This document preserves the **Path A** architecture as a clean fallback or future companion
design alongside the primary **Path B** (Looped-MoE Transformer) plan in
[looped-moe-plan.md](looped-moe-plan.md).

---

## 1. Concept

> *"A senior engineer in your USB stick! No processor, no cloud, no idea what your code does."*

A rubber-ducking USB device whose personality is a **tired, terse, unimpressed senior engineer**
who has seen everything. Rubber ducking works because explaining a bug makes the engineer find
it themselves — so the duck never needs to understand code. It only needs to ask the right kind
of question, challenge vague words, and take undeserved credit.

```
You:  my motor controller randomly resets
Duck: "Randomly." Sure. What else happens at that moment?
You:  the motor starts
Duck: Interesting. And who shares a power supply with the motor?
You:  ...oh
Duck: You're welcome. That's one bread.
```

**Domain split:** ~80% hardware / embedded / FPGA bugs, ~20% universal software debugging.

---

## 2. How It Works Without a Processor

| Stage | Design | Hardware Cost |
|---|---|---|
| **Read** | Hash each sliding group of 3 letters (character 3-gram) as the user types. Tolerates typos and needs no dictionary. | ~150 LUTs, streaming |
| **Classify** | Each hash indexes a row of small weights in SPI flash, added into running accumulators for ~64 topics (power, timing, buses, `"it worked yesterday"`). Additions only — no multipliers. `4,096 × 64 × 4-bit = 128 KB`. | ~300 LUTs, <1 ms per line |
| **Track stage** | Finite state machine advancing through `symptom → what changed → evidence → assumptions → resolution`. | ~150 LUTs |
| **Reply** | Pick an unused reply line from flash for `(topic, stage)`, optionally quoting one word back from the input buffer. ~300–1,000 replies take ~25–80 KB. | ~200 LUTs |

**Honest positioning:** This is a single-layer (or 2-layer) trained classifier, so *"tiny neural
network"* is accurate, whereas *"LLM"* is not. Replies live in flash, so *"16 KB of RAM"* is
true but not the whole story.

---

## 3. Standalone USB UX Details

- **Zero host software:** Plug into any computer, open any serial terminal (`screen`, `picocom`,
  PuTTY, WebSerial).
- **Silence timer:** If the user stops typing mid-explanation, wait and print `"Go on."`
- **Vague-word traps:** `"randomly"`, `"should"`, `"impossible"`, `"pretty sure"`, and
  `"nothing changed"` always get challenged.
- **Lost fallback:** `"Explain it to me like I'm a duck."`
- **Performance review:** Typing `bye` prints a session summary:
  `"4 questions asked. 1 bug found. By you."`
- **Eye LED:** Blinks while "thinking", using a deliberate fake delay because the real
  classification finishes in under a millisecond.
- **Enclosure:** 3D-printed rubber duck shell exposing the USB connector and eye LED.

---

## 4. Trade-offs vs. Path B (Looped-MoE Transformer)

| Dimension | Path A (Trigram NN + FSM) | Path B (Looped-MoE Transformer) |
|---|---|---|
| Host software needed | None (pure ASCII over USB CDC) | None (on-chip tokenizer + terminal) |
| Text quality & risk | Zero garbling; sharp, exact jokes | Generative; needs strong data & testing |
| FPGA resource usage | ~20–40% LUTs, ~200 KB flash | **32/32 BRAM, ~80–89% LUTs, ~95–97% flash** |
| Build complexity | Low (days) | High (weeks, ML + fixed-point + RTL) |
| "Cool factor" | Very high (ultra-clean tiny NN) | Maximum (full Looped-MoE transformer) |

---

## 5. Build Order (If Pursued Later)

1. Prototype the trigram classifier, stage FSM, vague-word interceptor, and reply bank in Python.
2. Test it with friends on real hardware/embedded bugs (if it isn't funny in Python, the FPGA
   won't save it).
3. Port to Verilog in order: USB serial echo → trigram hash + flash classifier → stage FSM &
   reply streamer → silence timer, stats, and eye LED.
4. Put it in a 3D-printed duck shell.
