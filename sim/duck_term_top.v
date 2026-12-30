// Full-chip Verilator top for Duck BX (terminal + brain + Quad-SPI flash + mood LED).
// Uses the exact flash bus mux from fpga/duck_top.v.
module duck_term_top #(
    parameter IDLE_TICK_BIT = 9,
    parameter BOOT_TICK_BIT = 4,
    parameter DTR_TICKS     = 6'd4
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       dtr,
    input  wire [7:0] rx,
    input  wire       rx_valid,
    output wire       rx_ready,
    output wire [7:0] tx,
    output wire       tx_valid,
    input  wire       tx_ready,
    output wire       led,
    output wire [2:0] mood,
    output wire       go_boot,
    output wire       cs_n,
    output wire       sck_en,
    output wire       io0_out,
    output wire       io_oe,
    input  wire [3:0] io_in
);
    wire forget, adaptive, allow_halt, no_repeat, stir, tok_valid, think, ready, out_valid;
    wire [1:0] jitter;
    wire [9:0] tok, out_tok, react_tok;
    wire [2:0] out_loops, tok_mood;
    wire first, nudge, thinking, tick_idle, tick_boot;

    wire        lbuf_we;
    wire [6:0]  lbuf_addr;
    wire [15:0] lbuf_wd, lbuf_q;

    wire        term_fs, term_fp, brain_fs, brain_fp;
    wire [23:0] term_fa, brain_fa;
    wire        fv;
    wire [3:0]  fd;

    wire        term_fl_use = ready && !tok_valid;
    wire        fl_start_m  = term_fl_use ? term_fs : brain_fs;
    wire [23:0] fl_addr_m   = term_fl_use ? term_fa : brain_fa;
    wire        fl_pop_m    = term_fl_use ? term_fp : brain_fp;

    duck_terminal #(.DTR_TICKS(DTR_TICKS)) term (
        .clk(clk), .rst(rst),
        .rx(rx), .rx_valid(rx_valid), .rx_ready(rx_ready),
        .tx(tx), .tx_valid(tx_valid), .tx_ready(tx_ready),
        .forget(forget), .jitter(jitter), .no_repeat(no_repeat), .adaptive(adaptive), .allow_halt(allow_halt),
        .stir(stir), .tok_valid(tok_valid), .tok(tok), .think(think),
        .ready(ready), .out_valid(out_valid), .out_tok(out_tok), .out_loops(out_loops),
        .lbuf_we(lbuf_we), .lbuf_addr(lbuf_addr), .lbuf_wd(lbuf_wd), .lbuf_q(lbuf_q),
        .fl_start(term_fs), .fl_addr(term_fa), .fl_valid(fv), .fl_data(fd), .fl_pop(term_fp),
        .first(first), .nudge(nudge), .react_tok(react_tok), .tok_mood(tok_mood),
        .tick_idle(tick_idle), .tick_boot(tick_boot), .dtr(dtr),
        .thinking(thinking), .go_boot(go_boot)
    );

    duck_brain #(.TABLES("rtl/")) mind (
        .clk(clk), .rst(rst || forget),
        .tok_valid(tok_valid), .tok(tok), .think(think),
        .adaptive(adaptive), .allow_halt(allow_halt),
        .jitter(jitter), .no_repeat(no_repeat), .stir(stir),
        .ready(ready), .out_valid(out_valid), .out_tok(out_tok), .out_loops(out_loops),
        .fl_start(brain_fs), .fl_addr(brain_fa), .fl_valid(fv), .fl_data(fd), .fl_pop(brain_fp),
        .lbuf_we(lbuf_we), .lbuf_addr(lbuf_addr), .lbuf_wd(lbuf_wd), .lbuf_q(lbuf_q)
    );

    duck_flash_reader flash (
        .clk(clk), .rst(rst),
        .start(fl_start_m), .addr(fl_addr_m),
        .valid(fv), .data(fd), .pop(fl_pop_m),
        .cs_n(cs_n), .sck_en(sck_en), .io0_out(io0_out), .io_oe(io_oe), .io_in(io_in)
    );

    duck_mood_led #(
        .TABLES("rtl/"),
        .IDLE_TICK_BIT(IDLE_TICK_BIT),
        .BOOT_TICK_BIT(BOOT_TICK_BIT)
    ) face (
        .clk(clk), .rst(rst),
        .first(first), .nudge(nudge), .tok(react_tok), .thinking(thinking),
        .mood(mood), .tok_mood(tok_mood),
        .tick_idle(tick_idle), .tick_boot(tick_boot), .led(led)
    );
endmodule
