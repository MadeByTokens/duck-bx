// Verilator bit-exact testbench for duck_brain + duck_flash_reader (Quad-SPI 0x6B).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#include "Vduck_brain_top.h"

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

int main(int argc, char **argv) {
    Vduck_brain_top t;
    QuadFlash fl;
    unsigned long cyc = 0;
    std::ifstream w("sim/build/duck_weights.bin", std::ios::binary);
    fl.mem.assign(std::istreambuf_iterator<char>(w), {});
    if (fl.mem.empty()) { puts("no duck_weights.bin"); return 1; }

    auto tick = [&] {
        t.clk = 0; t.eval();
        bool sck = t.sck_en, cs = !t.cs_n;
        int io0 = t.io0_out;
        t.io_in = fl.out; t.eval();
        if (!cs) fl.deselect();
        else if (sck) fl.rise(io0);
        t.clk = 1; t.eval();
        if (cs && sck) fl.fall();
        cyc++;
    };

    std::ifstream ex("sim/build/duck_expected.txt");
    if (!ex) { puts("no duck_expected.txt"); return 1; }
    std::string line;
    int cur_adaptive = 0;
    int thinks = 0, bad_tok = 0, bad_loop = 0, reads = 0;
    int full_n = 0, ad_n = 0;
    unsigned long full_c = 0, ad_c = 0, read_c = 0, worst_full = 0, worst_ad = 0;

    while (std::getline(ex, line)) {
        if (line.rfind("reset", 0) == 0) {
            std::istringstream rs(line);
            std::string tag;
            rs >> tag >> cur_adaptive;
            t.rst = 1; t.tok_valid = 0; tick(); tick(); t.rst = 0;
            for (int k = 0; k < 1100; k++) tick();
            continue;
        }
        std::istringstream s(line);
        int tok, think, allow_halt, jit, want_tok, want_loops;
        std::string experts_csv;
        s >> tok >> think >> allow_halt >> jit >> want_tok >> want_loops >> experts_csv;
        int no_rep = 0;
        if (!(s >> no_rep)) no_rep = 0;
        t.tok = tok;
        t.think = think;
        t.adaptive = cur_adaptive;
        t.allow_halt = allow_halt;
        t.jitter = jit;
        t.no_repeat = no_rep;
        t.tok_valid = 1;
        unsigned long c0 = cyc;
        tick();
        t.tok_valid = 0;
        int got_tok = -1, got_loops = -1;
        do {
            tick();
            if (t.out_valid) { got_tok = t.out_tok; got_loops = t.out_loops; }
            if (cyc - c0 > 4000000) {
                printf("HANG on tok=%d think=%d ad=%d jit=%d (after %d thinks)\n", tok, think, cur_adaptive, jit, thinks);
                return 1;
            }
        } while (!t.ready);
        unsigned long used = cyc - c0;
        if (think) {
            thinks++;
            if (cur_adaptive) { ad_n++; ad_c += used; if (used > worst_ad) worst_ad = used; }
            else              { full_n++; full_c += used; if (used > worst_full) worst_full = used; }
            if (got_tok != want_tok) {
                if (bad_tok++ < 10)
                    printf("TOK MISMATCH #%d (ad=%d j=%d ah=%d): got=%d want=%d (loops got=%d want=%d)\n",
                           thinks, cur_adaptive, jit, allow_halt, got_tok, want_tok, got_loops, want_loops);
                if (argc > 1) return 1;
            }
            if (got_loops != want_loops) {
                if (bad_loop++ < 10)
                    printf("LOOP MISMATCH #%d (ad=%d j=%d ah=%d): got=%d want=%d (tok got=%d want=%d)\n",
                           thinks, cur_adaptive, jit, allow_halt, got_loops, want_loops, got_tok, want_tok);
                if (argc > 1) return 1;
            }
        } else {
            reads++; read_c += used;
        }
    }

    printf("%d/%d tokens match, %d/%d loop counts match\n",
           thinks - bad_tok, thinks, thinks - bad_loop, thinks);
    if (full_n)
        printf("full token:     %lu clocks (%.1f ms @ 16 MHz, worst %.1f ms)\n",
               full_c / full_n, full_c / full_n / 16e3, worst_full / 16e3);
    if (ad_n)
        printf("adaptive token: %lu clocks (%.1f ms @ 16 MHz, worst %.1f ms)\n",
               ad_c / ad_n, ad_c / ad_n / 16e3, worst_ad / 16e3);
    if (reads)
        printf("read token:     %lu clocks (%.1f ms @ 16 MHz)\n",
               read_c / reads, read_c / reads / 16e3);
    return (bad_tok != 0 || bad_loop != 0);
}
