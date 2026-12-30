// Duck BX on the TinyFPGA BX: standalone Looped-MoE rubber duck over USB serial.
// Plug into any computer and open any serial terminal — no host software needed.
// Also supports the bit-7=1 binary verification/bootloader protocol.
module duck_top #(
    parameter SELF_RETURN = 0      // test builds: back to bootloader after 67 s without host RX
) (
    input  wire CLK,
    output wire LED,
    inout  wire USBP,
    inout  wire USBN,
    output wire USBPU,
    output wire SPI_SS,
    output wire SPI_SCK,
    inout  wire SPI_IO0,
    input  wire SPI_IO1,
    inout  wire SPI_IO2,
    inout  wire SPI_IO3
);
    // ---- clocks: 16 MHz for the brain & terminal, 48 MHz for USB
    wire clk = CLK, clk48, lock;
    SB_PLL40_CORE #(
        .FEEDBACK_PATH("SIMPLE"),
        .DIVR(4'd0),
        .DIVF(7'd47),
        .DIVQ(3'd4),
        .FILTER_RANGE(3'b001)
    ) pll (
        .REFERENCECLK(CLK),
        .PLLOUTGLOBAL(clk48),
        .LOCK(lock),
        .BYPASS(1'b0),
        .RESETB(1'b1)
    );
    reg [7:0] por = 0;
    wire rst = !por[7];
    always @(posedge clk) if (rst) por <= lock ? por + 1 : 0;

    // ---- USB serial port (CDC ACM)
    wire dp_pu, tx_en, dp_tx, dn_tx, dp_rx, dn_rx, configured, dtr;
    wire [7:0] rx, tx;
    wire rx_valid, rx_ready, tx_valid, tx_ready;
    usb_cdc #(
        .VENDORID(16'h1209),
        .PRODUCTID(16'h0001),
        .USE_APP_CLK(1),
        .APP_CLK_FREQ(16)
    ) usb (
        .clk_i(clk48), .rstn_i(!rst), .app_clk_i(clk),
        .out_data_o(rx), .out_valid_o(rx_valid), .out_ready_i(rx_ready),
        .in_data_i(tx), .in_valid_i(tx_valid), .in_ready_o(tx_ready),
        .frame_o(), .configured_o(configured), .dtr_o(dtr),
        .dp_pu_o(dp_pu), .tx_en_o(tx_en),
        .dp_tx_o(dp_tx), .dn_tx_o(dn_tx),
        .dp_rx_i(dp_rx), .dn_rx_i(dn_rx)
    );
    SB_IO #(.PIN_TYPE(6'b101001)) io_p (.PACKAGE_PIN(USBP),  .OUTPUT_ENABLE(tx_en), .D_OUT_0(dp_tx), .D_IN_0(dp_rx));
    SB_IO #(.PIN_TYPE(6'b101001)) io_n (.PACKAGE_PIN(USBN),  .OUTPUT_ENABLE(tx_en), .D_OUT_0(dn_tx), .D_IN_0(dn_rx));
    SB_IO #(.PIN_TYPE(6'b101001)) io_u (.PACKAGE_PIN(USBPU), .OUTPUT_ENABLE(dp_pu), .D_OUT_0(1'b1));

    // ---- Duck BX core: terminal + 32/32 BRAM Looped-MoE brain + Quad-SPI + mood LED
    wire forget, adaptive, allow_halt, no_repeat, stir, tok_valid, think, ready, out_valid;
    wire [1:0] jitter;
    wire [9:0] tok, out_tok, react_tok;
    wire [2:0] out_loops, tok_mood, mood;
    wire first, nudge, thinking, go_boot, tick_idle, tick_boot;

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

    duck_terminal term (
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

    wire cs_n, sck_en, o0, io_oe, i0, i2, i3;
    duck_flash_reader flash (
        .clk(clk), .rst(rst),
        .start(fl_start_m), .addr(fl_addr_m),
        .valid(fv), .data(fd), .pop(fl_pop_m),
        .cs_n(cs_n), .sck_en(sck_en),
        .io0_out(o0), .io_oe(io_oe),
        .io_in({i3, i2, SPI_IO1, i0})
    );

    duck_mood_led #(.TABLES("rtl/")) face (
        .clk(clk), .rst(rst),
        .first(first), .nudge(nudge), .tok(react_tok), .thinking(thinking),
        .mood(mood), .tok_mood(tok_mood),
        .tick_idle(tick_idle), .tick_boot(tick_boot), .led(LED)
    );

    // ---- Quad-SPI flash pins (IO0, IO2, IO3 bidirectional; IO2/IO3 held HIGH during CMD/WAKE)
    assign SPI_SS = cs_n;
    SB_IO #(.PIN_TYPE(6'b101001)) io_0 (.PACKAGE_PIN(SPI_IO0), .OUTPUT_ENABLE(io_oe), .D_OUT_0(o0),   .D_IN_0(i0));
    SB_IO #(.PIN_TYPE(6'b101001)) io_2 (.PACKAGE_PIN(SPI_IO2), .OUTPUT_ENABLE(io_oe), .D_OUT_0(1'b1), .D_IN_0(i2));
    SB_IO #(.PIN_TYPE(6'b101001)) io_3 (.PACKAGE_PIN(SPI_IO3), .OUTPUT_ENABLE(io_oe), .D_OUT_0(1'b1), .D_IN_0(i3));
    SB_IO #(.PIN_TYPE(6'b010001)) io_c (.PACKAGE_PIN(SPI_SCK), .OUTPUT_CLK(clk), .CLOCK_ENABLE(1'b1), .D_OUT_0(1'b0), .D_OUT_1(sck_en));

    // ---- back to the bootloader (image 0), on request or after 67 s idle in test builds
    reg [30:0] quiet = 0;
    always @(posedge clk) quiet <= rx_valid || rst ? 0 : quiet + 1;
    SB_WARMBOOT warm (.BOOT(go_boot || (SELF_RETURN && quiet[30])), .S1(1'b0), .S0(1'b0));
endmodule
