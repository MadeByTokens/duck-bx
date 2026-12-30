// Full-chip Verilator testbench for Duck BX:
//   Test 1: Binary mode (ping, 561/561 tokens & loop counts with TX backpressure)
//   Test 2: Standalone ASCII serial console (mixed case, typos+backspace, CRLF,
//           ANSI arrow filter, exact reply match, bye perf review, silence nudge)
//   Test 3: Bootloader entry via both 0xB0 0x42 and /boot
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#include "Vduck_term_top.h"

struct QuadFlash {
    std::vector<unsigned char> mem;
    unsigned cmd = 0, bits = 0;
    int out = 0xF;
    void rise(int io0) {
        if (bits < 32) cmd = (cmd << 1) | (io0 & 1);
        bits++;
    }
    void fall() {
        if (bits < 40) return;
        if ((cmd >> 24) != 0x6B) {
            printf("bad flash command %02x (expected 0x6B)\n", cmd >> 24);
            exit(1);
        }
        unsigned long p = (unsigned long)(cmd & 0xffffff) * 2 + (bits - 40);
        unsigned long a = p / 2 - 0x50000;
        unsigned char b = (a < mem.size()) ? mem[a] : 0xff;
        out = (p % 2 == 0) ? ((b >> 4) & 0xF) : (b & 0xF);
    }
    void deselect() { cmd = bits = 0; out = 0xF; }
};

int main() {
    Vduck_term_top t;
    QuadFlash fl;
    std::ifstream w("sim/build/duck_weights.bin", std::ios::binary);
    fl.mem.assign(std::istreambuf_iterator<char>(w), {});
    if (fl.mem.empty()) { puts("no duck_weights.bin"); return 1; }

    unsigned long cyc = 0;
    unsigned rng = 0x12345678u;
    bool backpressure = false;
    std::string rx_buf;

    auto next_rand = [&] {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };

    auto tick = [&](bool *rx_acc = nullptr) {
        t.tx_ready = backpressure ? ((next_rand() & 3u) != 0u) : 1;
        t.clk = 0; t.eval();
        bool sck = t.sck_en, cs = !t.cs_n;
        int io0 = t.io0_out;
        t.io_in = fl.out; t.eval();
        bool tx_fire = t.tx_valid && t.tx_ready;
        unsigned char tx_byte = (unsigned char)t.tx;
        if (rx_acc) *rx_acc = t.rx_ready;
        if (!cs) fl.deselect();
        else if (sck) fl.rise(io0);
        t.clk = 1;
        t.eval();
        if (cs && sck) fl.fall();
        if (tx_fire) rx_buf.push_back((char)tx_byte);
        cyc++;
    };

    auto hard_reset = [&] {
        rx_buf.clear();
        t.rst = 1; t.dtr = 0; t.rx_valid = 0; t.tx_ready = 1;
        tick(); tick();
        t.rst = 0;
        for (int k = 0; k < 1100; k++) tick();
    };

    auto send_byte = [&](unsigned char b) {
        t.rx = b; t.rx_valid = 1;
        unsigned long c0 = cyc;
        bool accepted = false;
        while (!accepted) {
            tick(&accepted);
            if (cyc - c0 > 40000000) {
                printf("HANG waiting rx_ready for byte 0x%02x (ready=%d)\n", b, (int)t.rx_ready);
                exit(1);
            }
        }
        t.rx_valid = 0;
    };

    auto send_str = [&](const std::string &s) {
        for (unsigned char c : s) send_byte(c);
    };

    auto wait_bytes = [&](size_t n, unsigned long max_cyc = 80000000) {
        unsigned long c0 = cyc;
        while (rx_buf.size() < n) {
            tick();
            if (cyc - c0 > max_cyc) {
                printf("TIMEOUT waiting %zu bytes (got %zu): '%s'\n", n, rx_buf.size(), rx_buf.c_str());
                exit(1);
            }
        }
    };

    auto wait_prompt = [&](unsigned long max_cyc = 80000000) {
        unsigned long c0 = cyc;
        while (rx_buf.size() < 2 || rx_buf.substr(rx_buf.size() - 2) != "> ") {
            tick();
            if (cyc - c0 > max_cyc) {
                printf("TIMEOUT waiting prompt, got: '%s'\n", rx_buf.c_str());
                exit(1);
            }
        }
    };

    // =========================================================================
    // Test 1: Binary mode (ping + 561/561 bit-exact with TX backpressure)
    // =========================================================================
    puts("[Test 1] Binary mode (ping + 561/561 bit-exact + TX backpressure)...");
    hard_reset();
    backpressure = true;

    send_byte(0xA0);
    wait_bytes(1);
    if ((unsigned char)rx_buf[0] != 0xA5) {
        printf("PING FAILED: got 0x%02x\n", (unsigned char)rx_buf[0]);
        return 1;
    }
    rx_buf.clear();

    std::ifstream ex("sim/build/duck_expected.txt");
    if (!ex) { puts("no duck_expected.txt"); return 1; }
    std::string line;
    int thinks = 0, bad_tok = 0, bad_loop = 0;
    int cur_adaptive = 0;
    bool in_reply = false;
    int reset_idx = -1;
    while (std::getline(ex, line)) {
        if (line.rfind("reset", 0) == 0) {
            std::istringstream rs(line);
            std::string tag;
            rs >> tag >> cur_adaptive;
            reset_idx++;
            int block_jit = (reset_idx < 2) ? 0 : 1;
            send_byte(0x90);
            send_byte(cur_adaptive ? 0x92 : 0x91);
            send_byte(0x94 + block_jit);
            in_reply = false;
            continue;
        }
        std::istringstream s(line);
        int tok, think, allow_halt, jit, want_tok, want_loops;
        std::string experts_csv;
        s >> tok >> think >> allow_halt >> jit >> want_tok >> want_loops >> experts_csv;
        if (!think) {
            send_byte(0x80 | (tok >> 7));
            send_byte(tok & 0x7F);
            continue;
        }
        if (!in_reply) {
            send_byte(0x88 | (tok >> 7));
            send_byte(tok & 0x7F);
            in_reply = true;
        }
        wait_bytes(2);
        unsigned char b0 = (unsigned char)rx_buf[0];
        unsigned char b1 = (unsigned char)rx_buf[1];
        rx_buf.erase(0, 2);
        int got_tok = ((b0 & 7) << 7) | b1;
        int got_loops = (b0 >> 3) & 7;
        thinks++;
        if (got_tok != want_tok) {
            if (bad_tok++ < 10)
                printf("BIN TOK MISMATCH #%d (r=%d ad=%d j=%d ah=%d): got=%d want=%d (loops %d/%d)\n",
                       thinks, reset_idx, cur_adaptive, jit, allow_halt, got_tok, want_tok, got_loops, want_loops);
        }
        if (got_loops != want_loops) {
            if (bad_loop++ < 10)
                printf("BIN LOOP MISMATCH #%d (r=%d ad=%d j=%d ah=%d): got=%d want=%d (tok %d/%d)\n",
                       thinks, reset_idx, cur_adaptive, jit, allow_halt, got_loops, want_loops, got_tok, want_tok);
        }
        if (want_tok == 0) in_reply = false;
    }
    printf("Binary mode: %d/%d tokens match, %d/%d loop counts match\n",
           thinks - bad_tok, thinks, thinks - bad_loop, thinks);
    if (bad_tok || bad_loop || thinks == 0) return 1;

    // Test 0xB0 0x42 bootloader trigger
    send_byte(0xB0);
    send_byte(0x42);
    for (int k = 0; k < 20; k++) tick();
    if (!t.go_boot) { puts("FAIL: 0xB0 0x42 did not assert go_boot"); return 1; }
    puts("[Test 1b] Binary 0xB0 0x42 -> go_boot=1 PASS");

    // Test 1c: DTR rising edge cancelled immediately by binary PING (no stray banner)
    hard_reset();
    t.dtr = 1;
    for (int k = 0; k < 10; k++) tick(); // allow 2-FF synchronizer to latch dtr_rise
    send_byte(0xA0);
    wait_bytes(1);
    if ((unsigned char)rx_buf[0] != 0xA5) {
        printf("FAIL: DTR+PING expected 0xA5, got 0x%02x\n", (unsigned char)rx_buf[0]);
        return 1;
    }
    rx_buf.clear();
    for (int k = 0; k < 600; k++) tick();
    if (!rx_buf.empty()) {
        printf("FAIL: DTR banner leaked after binary PING: '%s'\n", rx_buf.c_str());
        return 1;
    }
    puts("[Test 1c] Binary PING cancels DTR auto-banner PASS");

    // =========================================================================
    // Test 2: Standalone ASCII Serial Console (zero host tokenizer!)
    // =========================================================================
    puts("[Test 2] Standalone ASCII serial console (DTR banner + 7-turn chat + editing + stats)...");
    hard_reset();
    backpressure = false;

    // Test 2a: DTR 0->1 automatically emits banner without sending any RX byte
    rx_buf.clear();
    t.dtr = 1;
    wait_prompt();
    if (rx_buf.find("Duck BX. Senior listener, unpaid.") == std::string::npos) {
        printf("DTR BANNER FAIL: '%s'\n", rx_buf.c_str());
        return 1;
    }
    // Reconnect (DTR 0->1 again) also automatically emits banner
    t.dtr = 0;
    for (int k = 0; k < 10; k++) tick();
    rx_buf.clear();
    t.dtr = 1;
    wait_prompt();
    if (rx_buf.find("Duck BX. Senior listener, unpaid.") == std::string::npos) {
        printf("DTR RECONNECT BANNER FAIL: '%s'\n", rx_buf.c_str());
        return 1;
    }
    puts("  DTR connect + reconnect auto-banner OK");

    auto cmd_ascii = [&](const std::string &cmd, const std::string &expect) {
        rx_buf.clear();
        send_str(cmd);
        wait_prompt();
        if (rx_buf.find(expect) == std::string::npos) {
            printf("CMD '%s' FAIL: got '%s', want '%s'\n", cmd.c_str(), rx_buf.c_str(), expect.c_str());
            exit(1);
        }
    };

    cmd_ascii("/reset\r", "[memory cleared]");
    cmd_ascii("/noise 0\r", "[noise 0]");
    cmd_ascii("/adapt\r", "[adaptive depth]");

    // Feed 7 raw ASCII turns with mixed case, extra spaces, dropped char '$',
    // backspace typo correction, ANSI arrow sequence, and CRLF.
    struct Turn {
        std::string raw_in;
        std::string expect_face;
        std::string expect_text;
    };
    std::vector<Turn> turns = {
        {"  HEY   DUCK\x1b[A\r", "(-_-) ", "Oh good, another mystery with zero logs."},
        {"my motor contrX\x7f" "oller $randomly resets\r\n", "(o_-) ", "When did it last work for an hour straight?"},
        {"it only happens when the motor starts spinning\r", "(o_-) ", "Any timestamps for \"randomly\"? Or just vibes?"},
        {"...oh the motor and MCU share the same LDO\r", "(-_u) ", "Called it. In silence. With feathers."},
        {"my SPI display returns 0xFF every time\r", "(o_-) ", "\"spi.\" All 0xFF means MISO is floating or muted."},
        {"wait CPOL and CPHA were mode 0 instead of mode 3\r", "(o_-) ", "All 0x00 usually means shorted or dead MISO."},
        {"BYE\r", "(-_u) ", "Closing ticket. Credit belongs to the duck."},
    };

    for (size_t i = 0; i < turns.size(); i++) {
        rx_buf.clear();
        send_str(turns[i].raw_in);
        wait_prompt();
        std::string want = turns[i].expect_face + turns[i].expect_text;
        if (rx_buf.find(want) == std::string::npos) {
            printf("TURN %zu FAIL:\n  want: %s\n  got:  %s\n", i, want.c_str(), rx_buf.c_str());
            return 1;
        }
        printf("  turn %zu OK: %s\n", i, want.c_str());
        if (i == turns.size() - 1) {
            std::string stat_want = "[4 questions asked. 1 bug found. By you.]";
            if (rx_buf.find(stat_want) == std::string::npos) {
                printf("PERF REVIEW FAIL:\n  want: %s\n  got:  %s\n", stat_want.c_str(), rx_buf.c_str());
                return 1;
            }
            printf("  perf review OK: %s\n", stat_want.c_str());
        }
    }

    // Anti-repetition check: 5x "help\r" at /noise 1 -> 5 distinct replies
    puts("[Test 2c] Hardware 4-slot anti-repetition (5x 'help' at /noise 1)...");
    cmd_ascii("/reset\r", "[memory cleared]");
    cmd_ascii("/noise 1\r", "[noise 1]");
    std::vector<std::string> seen_rep;
    for (int k = 0; k < 5; k++) {
        rx_buf.clear();
        send_str("help\r");
        wait_prompt();
        size_t nl = rx_buf.find("\r\n");
        size_t nl2 = (nl != std::string::npos) ? rx_buf.find("\r\n", nl + 2) : std::string::npos;
        std::string reply = (nl != std::string::npos && nl2 != std::string::npos)
            ? rx_buf.substr(nl + 2, nl2 - nl - 2)
            : rx_buf;
        printf("  help #%d: %s\n", k + 1, reply.c_str());
        for (const auto &prev : seen_rep) {
            if (prev == reply) {
                printf("ANTI-REPEAT FAIL: duplicate reply '%s' on attempt #%d\n", reply.c_str(), k + 1);
                return 1;
            }
        }
        seen_rep.push_back(reply);
    }
    puts("  anti-repetition 5/5 distinct PASS");

    // Silence timer nudge + mid-line restore check (IDLE_TICK_BIT=9 -> 8*1024=8192 cycles)
    puts("[Test 2b] Silence timer nudge + mid-line restore...");
    rx_buf.clear();
    send_str("half typ");
    wait_bytes(8);
    rx_buf.clear();
    for (int k = 0; k < 10000; k++) tick();
    if (rx_buf.find("(._.) Go on.\r\n> half typ") == std::string::npos) {
        printf("NUDGE FAIL: got '%s'\n", rx_buf.c_str());
        return 1;
    }
    if (t.mood != 4) { printf("NUDGE MOOD FAIL: got %d want 4\n", t.mood); return 1; }
    puts("  silence nudge + line restore + WAITING LED mood OK");

    // Test /boot slash command
    send_str("\x03");
    wait_prompt();
    rx_buf.clear();
    send_str("/boot\r");
    for (int k = 0; k < 2000 && !t.go_boot; k++) tick();
    if (!t.go_boot) { printf("FAIL: /boot did not assert go_boot (got '%s')\n", rx_buf.c_str()); return 1; }
    if (rx_buf.find("[bootloader]") == std::string::npos) {
        printf("FAIL: /boot missing message (got '%s')\n", rx_buf.c_str());
        return 1;
    }
    puts("[Test 3] ASCII /boot -> [bootloader] + go_boot=1 PASS");
    puts("ALL FULL-CHIP VERILATOR TESTS PASSED!");
    return 0;
}
