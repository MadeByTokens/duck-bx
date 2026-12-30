"""Verify Duck BX running on the TinyFPGA BX.

  python3 host/duck_check.py --port /dev/ttyACM0              # binary + raw ASCII check
  python3 host/duck_check.py --port /dev/ttyACM0 --binary-only
  python3 host/duck_check.py --port /dev/ttyACM0 --ascii-only
  python3 host/duck_check.py --port /dev/ttyACM0 --bootloader

Needs only pyserial. Uses zero host tokenizer in --ascii-only / Part B.
"""
import argparse
import os
import sys
import time

import serial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORGET, ADAPT_OFF, ADAPT_ON, NOISE, PING, BOOTLOADER = 0x90, 0x91, 0x92, 0x94, 0xA0, bytes([0xB0, 0x42])

ASCII_TURNS = [
    ("  HEY   DUCK\r", "(-_-) Oh good, another mystery with zero logs."),
    ("my motor contrX\x7foller $randomly resets\r\n", "(o_-) When did it last work for an hour straight?"),
    ("it only happens when the motor starts spinning\r", '(o_-) Any timestamps for "randomly"? Or just vibes?'),
    ("...oh the motor and MCU share the same LDO\r", "(-_u) Called it. In silence. With feathers."),
    ("my SPI display returns 0xFF every time\r", '(o_-) "spi." All 0xFF means MISO is floating or muted.'),
    ("wait CPOL and CPHA were mode 0 instead of mode 3\r", "(o_-) All 0x00 usually means shorted or dead MISO."),
    ("BYE\r", "(-_u) Closing ticket. Credit belongs to the duck."),
]


def ping(s):
    s.reset_input_buffer()
    s.write(bytes([PING]))
    s.flush()
    r = s.read(1)
    if r != b"\xa5":
        sys.exit(f"PING failed: got {r!r} (expected b'\\xa5')")


def send_tok(s, tok, think=False):
    s.write(bytes([0x80 | (int(think) << 3) | (tok >> 7), tok & 0x7F]))


def read_tok(s):
    b = s.read(2)
    if len(b) != 2:
        raise TimeoutError(f"short reply from board: got {len(b)} bytes ({b!r})")
    tok = ((b[0] & 7) << 7) | b[1]
    loops = (b[0] >> 3) & 7
    return tok, loops


def run_binary_check(s, exp_path):
    print("[Part A] Binary bit-exact verification (4 runs: jitter=0/1 x adaptive=0/1)")
    ping(s)
    thinks = bad_tok = bad_loop = 0
    full_ms, ad_ms, ad_loops = [], [], []
    cur_adaptive = 0
    reset_idx = -1
    in_reply = False
    t0 = 0.0

    with open(exp_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("reset"):
                cur_adaptive = int(line.split()[1])
                reset_idx += 1
                block_jit = 0 if reset_idx < 2 else 1
                s.write(bytes([FORGET, ADAPT_ON if cur_adaptive else ADAPT_OFF, NOISE + block_jit]))
                s.flush()
                in_reply = False
                continue
            parts = line.split()
            tok, think, allow_halt, jit, want_tok, want_loops = map(int, parts[:6])
            if not think:
                send_tok(s, tok, False)
                continue
            if not in_reply:
                t0 = time.monotonic()
                send_tok(s, tok, True)
                s.flush()
                in_reply = True
            got_tok, got_loops = read_tok(s)
            dt_ms = (time.monotonic() - t0) * 1000.0
            t0 = time.monotonic()
            thinks += 1
            if cur_adaptive:
                ad_ms.append(dt_ms)
                ad_loops.append(got_loops)
            else:
                full_ms.append(dt_ms)
            if got_tok != want_tok:
                if bad_tok < 10:
                    print(f"  TOK MISMATCH #{thinks} (r={reset_idx} ad={cur_adaptive} j={jit} ah={allow_halt}): "
                          f"got={got_tok} want={want_tok} (loops {got_loops}/{want_loops})")
                bad_tok += 1
            if got_loops != want_loops:
                if bad_loop < 10:
                    print(f"  LOOP MISMATCH #{thinks} (r={reset_idx} ad={cur_adaptive} j={jit} ah={allow_halt}): "
                          f"got={got_loops} want={want_loops} (tok {got_tok}/{want_tok})")
                bad_loop += 1
            if want_tok == 0:
                in_reply = False

    print(f"  Result: {thinks - bad_tok}/{thinks} tokens match, {thinks - bad_loop}/{thinks} loop counts match")
    if full_ms:
        print(f"  Full 4-loop: {sum(full_ms)/len(full_ms):.1f} ms/tok avg, {max(full_ms):.1f} ms worst")
    if ad_ms:
        print(f"  Adaptive:    {sum(ad_ms)/len(ad_ms):.1f} ms/tok avg, {max(ad_ms):.1f} ms worst, "
              f"{sum(ad_loops)/len(ad_loops):.2f} loops avg")
    return bad_tok == 0 and bad_loop == 0 and thinks > 0


def read_until_prompt(s, timeout=15.0):
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = s.read(s.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
            if buf.endswith(b"> "):
                return buf.decode("ascii", errors="replace")
    raise TimeoutError(f"timeout waiting for prompt; got {buf.decode('ascii', errors='replace')!r}")


def send_ascii(s, text, timeout=15.0):
    # Stream bytes slightly like a real terminal
    for ch in text.encode("ascii"):
        s.write(bytes([ch]))
        s.flush()
    return read_until_prompt(s, timeout=timeout)


def run_ascii_check(s):
    print("\n[Part B] Standalone raw ASCII serial console verification (zero host tokenizer!)")
    s.reset_input_buffer()
    # Ensure clean reset and deterministic noise 0 + adaptive depth via slash commands
    out = send_ascii(s, "/reset\r")
    assert "[memory cleared]" in out, f"/reset failed: {out!r}"
    out = send_ascii(s, "/noise 0\r")
    assert "[noise 0]" in out, f"/noise 0 failed: {out!r}"
    out = send_ascii(s, "/adapt\r")
    assert "[adaptive depth]" in out, f"/adapt failed: {out!r}"

    ok = True
    for i, (raw_in, want) in enumerate(ASCII_TURNS):
        t0 = time.monotonic()
        out = send_ascii(s, raw_in)
        dt_ms = (time.monotonic() - t0) * 1000.0
        clean = out.replace("\r", "").replace("\n", " | ")
        matched = want in out
        print(f"  turn {i}: {'OK' if matched else 'FAIL'} ({dt_ms:.0f} ms) -> {clean}")
        if not matched:
            print(f"    expected substring: {want!r}")
            ok = False
        if i == len(ASCII_TURNS) - 1:
            stat_want = "[4 questions asked. 1 bug found. By you.]"
            if stat_want not in out:
                print(f"    PERF REVIEW FAIL: expected {stat_want!r}")
                ok = False
            else:
                print(f"  perf review OK: {stat_want}")

    # Restore interactive defaults
    send_ascii(s, "/noise 1\r")
    send_ascii(s, "/reset\r")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    default_exp = f"{ROOT}/sim/build/duck_expected.txt"
    if not os.path.exists(default_exp):
        default_exp = f"{ROOT}/release/duck_expected.txt"
    p.add_argument("--expected", default=default_exp)
    p.add_argument("--binary-only", action="store_true")
    p.add_argument("--ascii-only", action="store_true")
    p.add_argument("--bootloader", action="store_true")
    a = p.parse_args()

    with serial.Serial(a.port, timeout=3, write_timeout=3, exclusive=True) as s:
        if a.bootloader:
            s.write(BOOTLOADER)
            s.flush()
            return
        ok = True
        if not a.ascii_only:
            ok = run_binary_check(s, a.expected) and ok
        if not a.binary_only:
            ok = run_ascii_check(s) and ok
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
