module duck_brain_top (
    input  wire        clk, rst, tok_valid, think, adaptive, allow_halt, no_repeat,
    input  wire [9:0]  tok,
    input  wire [1:0]  jitter,
    output wire        ready, out_valid,
    output wire [9:0]  out_tok,
    output wire [2:0]  out_loops,
    output wire        cs_n, sck_en, io0_out, io_oe,
    input  wire [3:0]  io_in
);
    wire fs, fv, fp;
    wire [23:0] fa;
    wire [3:0]  fd;
    wire [15:0] unused_lbuf;
    duck_brain #(.TABLES("rtl/")) b (
        .clk(clk), .rst(rst), .tok_valid(tok_valid), .tok(tok),
        .think(think), .adaptive(adaptive), .allow_halt(allow_halt),
        .jitter(jitter), .no_repeat(no_repeat), .stir(1'b0),
        .ready(ready), .out_valid(out_valid), .out_tok(out_tok), .out_loops(out_loops),
        .fl_start(fs), .fl_addr(fa), .fl_valid(fv), .fl_data(fd), .fl_pop(fp),
        .lbuf_we(1'b0), .lbuf_addr(7'd0), .lbuf_wd(16'd0), .lbuf_q(unused_lbuf)
    );
    duck_flash_reader f (
        .clk(clk), .rst(rst), .start(fs), .addr(fa), .valid(fv), .data(fd), .pop(fp),
        .cs_n(cs_n), .sck_en(sck_en), .io0_out(io0_out), .io_oe(io_oe), .io_in(io_in)
    );
endmodule
