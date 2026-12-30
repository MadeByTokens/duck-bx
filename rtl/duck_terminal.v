// Dual-mode USB serial controller for Duck BX (slim flash-streamer edition).
//   1. Binary mode (rx[7]==1 + 2nd byte): bit-exact verification & bootloader control.
//      Host->Chip: 1000 t hhh, 0 lllllll  token {h,l}; t=1 replies
//                  0x90 forget | 0x91 adaptive off | 0x92 adaptive on (default)
//                  0x94..0x96 jitter 0..2 | 0xA0 -> 0xA5 ping | 0xB0 0x42 bootloader
//      Chip->Host: {2'b10, loops[2:0], tok[9:7]}, {1'b0, tok[6:0]}
//   2. Standalone ASCII mode (rx[7]==0): plug into any serial terminal (no host software).
//      Live echo, Backspace, ANSI filter, in-place normalizer in shared x0m[128:255],
//      on-chip greedy longest-match tokenizer & detokenizer via VOCAB_BASE,
//      fixed UI strings streamed from UI_BASE (0x07A800) with zero on-chip ROMs,
//      silence nudge ("Go on."), bye performance review, and /reset /adapt /full /noise /boot.
module duck_terminal #(
    parameter VOCAB_BASE = 24'h050000,
    parameter UI_BASE    = 24'h07A800,
    parameter LIMIT      = 40,
    parameter DTR_TICKS  = 6'd48       // 48 * 4.096 ms = 197 ms settle before auto-banner
) (
    input  wire        clk,
    input  wire        rst,
    // USB CDC byte stream
    input  wire [7:0]  rx,
    input  wire        rx_valid,
    output wire        rx_ready,
    output reg  [7:0]  tx,
    output reg         tx_valid,
    input  wire        tx_ready,
    // duck_brain control
    output reg         forget,
    output wire [1:0]  jitter,
    output wire        no_repeat,
    output reg         adaptive,
    output wire        allow_halt,
    output wire        stir,
    output reg         tok_valid,
    output reg  [9:0]  tok,
    output reg         think,
    input  wire        ready,
    input  wire        out_valid,
    input  wire [9:0]  out_tok,
    input  wire [2:0]  out_loops,
    // Shared x0m[128:255] line buffer port
    output reg         lbuf_we,
    output wire [6:0]  lbuf_addr,
    output reg  [15:0] lbuf_wd,
    input  wire [15:0] lbuf_q,
    // Shared Quad-SPI flash port (used only when ready && !tok_valid)
    output reg         fl_start,
    output reg  [23:0] fl_addr,
    input  wire        fl_valid,
    input  wire [3:0]  fl_data,
    output wire        fl_pop,
    // Mood LED, shared timers & bootloader
    output reg         first,
    output reg         nudge,
    output reg  [9:0]  react_tok,
    input  wire [2:0]  tok_mood,
    input  wire        tick_idle,
    input  wire        tick_boot,
    input  wire        dtr,
    output wire        thinking,
    output reg         go_boot
);
    localparam SPECIALS = 10'd48;
    localparam VOCAB    = 10'd768;
    localparam BOS      = 10'd0;
    localparam USER     = 10'd1;
    localparam DOC      = 10'd2;
    localparam T_GREET  = 10'd3;
    localparam T_BYE    = 10'd4;
    localparam T_THANKS = 10'd7;
    localparam T_COMPL  = 10'd8;
    localparam T_AHA    = 10'd46;

    // UI_BASE string offsets (must match model/duck_fixed.py UI_STRINGS)
    localparam [8:0] UI_BANNER  = 9'h028,
                     UI_PROMPT  = 9'h050,
                     UI_CRLF_PR = 9'h054,
                     UI_CTRLC   = 9'h05A,
                     UI_BS      = 9'h062,
                     UI_RESET   = 9'h068,
                     UI_FULL    = 9'h080,
                     UI_ADAPT   = 9'h098,
                     UI_N0      = 9'h0B0,
                     UI_N1      = 9'h0C0,
                     UI_N2      = 9'h0D0,
                     UI_BOOT    = 9'h0E0,
                     UI_CRLF    = 9'h0F0,
                     UI_NUDGE   = 9'h0F4,
                     UI_HELP    = 9'h108,
                     UI_STATS   = 9'h138;

    // States
    localparam S_IDLE       = 5'd0,
               S_STR_START  = 5'd1,
               S_STR_WAIT   = 5'd2,
               S_STR_RUN    = 5'd3,
               S_SLASH_R    = 5'd4,
               S_SLASH_CHK  = 5'd5,
               S_NOISE_SCAN = 5'd6,
               S_NOISE_WAIT = 5'd7,
               S_NORM_INIT  = 5'd8,
               S_NORM_R     = 5'd9,
               S_NORM_W     = 5'd10,
               S_FEED_BOS   = 5'd11,
               S_FEED_USER  = 5'd12,
               S_TOK_START  = 5'd13,
               S_TOK_WAIT   = 5'd14,
               S_TOK_SCAN   = 5'd15,
               S_TOK_FEED   = 5'd16,
               S_FEED_DOC   = 5'd17,
               S_RUN        = 5'd18,
               S_BIN_S1     = 5'd19,
               S_BIN_S2     = 5'd20,
               S_FACE_GO    = 5'd21,
               S_NEXT_TOK   = 5'd22,
               S_END_CRLF   = 5'd23,
               S_RESTORE_R  = 5'd24,
               S_RESTORE_W  = 5'd25,
               S_BOOT_DELAY = 5'd26;

    // Return targets after S_STR_RUN finishes a UI string
    localparam RET_IDLE    = 3'd0,
               RET_SLASH   = 3'd1,
               RET_NEXT    = 3'd2,
               RET_RESTORE = 3'd3,
               RET_BOOT    = 3'd4;

    reg [4:0]  state;
    reg [8:0]  str_off;
    reg [2:0]  str_ret;
    reg        str_is_detok;
    reg [1:0]  esc_state;
    reg        last_cr;
    reg        have_hi, boot_armed;
    reg [3:0]  hi;
    reg        bin_mode, ascii_active, greeted, nudged;
    reg [1:0]  jitter_cfg;
    reg [5:0]  said;
    reg [9:0]  next_tok;
    reg [2:0]  loops_r;
    reg        printed_any, was_bye;

    // Line buffer & normalizer indices
    reg [6:0]  line_len, rd_idx, wr_idx, total_len, pos;
    reg        prev_sp;
    reg [6:0]  user_toks;
    reg [6:0]  restore_idx;

    // Tokenizer / streamer state
    reg [1:0]  wait_n;
    reg [9:0]  cur_tok, best_tok;
    reg [3:0]  bidx, piece_len, best_len;
    reg        nib_hi, match_ok;
    reg [3:0]  hi_nib;

    // 2-digit BCD performance review stats
    reg [3:0]  q_tens, q_ones, b_tens, b_ones;

    // Small counters driven by duck_mood_led tick_idle / tick_boot pulses
    reg [2:0]  idle_cnt;
    reg [1:0]  boot_cnt;

    // 2-FF synchronizer + rising-edge detector for host DTR (from clk48 USB domain)
    reg [2:0]  dtr_sync;
    reg        dtr_pend;
    reg [5:0]  dtr_cnt;
    wire       dtr_rise = dtr_sync[1] && !dtr_sync[2];

    // Align halt & jitter with sim/duck_export.py:
    //   said==0 (DOC):        jitter=0, allow_halt=0
    //   said==1 (<reaction>): jitter=jitter_cfg, allow_halt=0
    //   said>=2 (body words): jitter=jitter_cfg, allow_halt=1
    assign jitter     = (said == 6'd0) ? 2'd0 : jitter_cfg;
    assign no_repeat  = (said == 6'd1) && (jitter_cfg != 2'd0);
    assign allow_halt = (said >= 6'd2);
    assign stir       = ascii_active && (jitter_cfg != 2'd0);
    assign thinking   = (state == S_RUN || state == S_FEED_BOS || state == S_FEED_USER ||
                         state == S_TOK_START || state == S_TOK_WAIT || state == S_TOK_SCAN ||
                         state == S_TOK_FEED || state == S_FEED_DOC || state == S_FACE_GO ||
                         state == S_NEXT_TOK || (str_is_detok && (state == S_STR_START ||
                         state == S_STR_WAIT || state == S_STR_RUN)));
    assign rx_ready   = (state == S_IDLE) && ready && !tok_valid && !tx_valid && !forget;
    assign fl_pop     = fl_valid && !fl_start && (
                            (state == S_TOK_SCAN) ||
                            (state == S_STR_RUN && !tx_valid)
                        );

    // Combinational helpers
    wire [7:0] fl_byte    = {hi_nib, fl_data};
    wire [7:0] rem_len    = {1'b0, total_len} - {1'b0, pos};
    wire       char_ok    = (bidx > piece_len) || (fl_byte == lbuf_q[7:0]);
    wire       beat_best  = match_ok && char_ok && (piece_len > best_len);
    wire [9:0] win_tok    = beat_best ? cur_tok : best_tok;
    wire [3:0] win_len    = beat_best ? piece_len : best_len;
    wire [6:0] step_len   = (win_len == 4'd0) ? 7'd1 : {3'b0, win_len};
    wire       is_last    = (next_tok == BOS) || (said == LIMIT);

    wire [7:0] norm_ch    = (lbuf_q[7:0] >= 8'h41 && lbuf_q[7:0] <= 8'h5A) ? (lbuf_q[7:0] | 8'h20) : lbuf_q[7:0];
    wire       keep_ch    = (norm_ch == 8'h20) || (norm_ch == 8'h21) || (norm_ch == 8'h22) ||
                            (norm_ch >= 8'h27 && norm_ch <= 8'h29) ||
                            (norm_ch >= 8'h2B && norm_ch <= 8'h3F) ||
                            (norm_ch == 8'h5F) ||
                            (norm_ch >= 8'h61 && norm_ch <= 8'h7A);

    // Combinational address mux for shared x0m[128:255] line buffer
    reg [6:0] lbuf_wa, lbuf_ra;
    assign lbuf_addr = lbuf_we ? lbuf_wa : lbuf_ra;
    always @* begin
        if (state == S_TOK_SCAN)
            lbuf_ra = pos + {3'b0, bidx} - 7'd1;
        else if (state == S_SLASH_R || state == S_NOISE_SCAN || state == S_NORM_R)
            lbuf_ra = rd_idx;
        else if (state == S_RESTORE_R)
            lbuf_ra = restore_idx;
        else
            lbuf_ra = 7'd0;
    end

    task start_ui(input [8:0] off, input [2:0] ret);
        begin
            str_is_detok <= 1'b0;
            str_off      <= off;
            str_ret      <= ret;
            state        <= S_STR_START;
        end
    endtask

    always @(posedge clk) begin
        tok_valid <= 1'b0;
        forget    <= 1'b0;
        first     <= 1'b0;
        nudge     <= 1'b0;
        lbuf_we   <= 1'b0;
        fl_start  <= 1'b0;
        if (tx_valid && tx_ready) tx_valid <= 1'b0;
        if (state != S_IDLE) idle_cnt <= 3'd0;
        dtr_sync <= {dtr_sync[1:0], dtr};
        if (dtr_rise) begin
            dtr_pend <= 1'b1;
            dtr_cnt  <= 6'd0;
        end

        case (state)
            S_IDLE: begin
                if (rx_valid && rx_ready) begin
                    dtr_pend   <= 1'b0;
                    idle_cnt   <= 3'd0;
                    nudged     <= 1'b0;
                    have_hi    <= 1'b0;
                    boot_armed <= 1'b0;
                    last_cr    <= 1'b0;

                    if (rx[7]) begin
                        // Binary command byte
                        ascii_active <= 1'b0;
                        esc_state    <= 2'd0;
                        case (rx[6:4])
                            3'd0: begin hi <= rx[3:0]; have_hi <= 1'b1; end
                            3'd1: begin
                                if (rx[2]) jitter_cfg <= rx[1:0];
                                else case (rx[1:0])
                                    2'd0: begin
                                        forget <= 1'b1;
                                        q_tens <= 0; q_ones <= 0; b_tens <= 0; b_ones <= 0;
                                    end
                                    2'd1: adaptive <= 1'b0;
                                    2'd2: adaptive <= 1'b1;
                                    default: ;
                                endcase
                            end
                            3'd2: begin tx <= 8'hA5; tx_valid <= 1'b1; end
                            3'd3: boot_armed <= 1'b1;
                            default: ;
                        endcase
                    end else if (boot_armed) begin
                        if (rx == 8'h42) go_boot <= 1'b1;
                    end else if (have_hi) begin
                        tok       <= {hi[2:0], rx[6:0]};
                        think     <= hi[3];
                        tok_valid <= 1'b1;
                        said      <= 6'd0;
                        bin_mode  <= 1'b1;
                        if (hi[3]) state <= S_RUN;
                    end else if (esc_state == 2'd1) begin
                        if (rx == 8'h5B || rx == 8'h4F) esc_state <= 2'd2;
                        else if (rx >= 8'h40 && rx <= 8'h7E) esc_state <= 2'd0;
                    end else if (esc_state == 2'd2) begin
                        if (rx >= 8'h40 && rx <= 8'h7E) esc_state <= 2'd0;
                    end else begin
                        // Standalone ASCII serial console
                        ascii_active <= 1'b1;
                        if (rx == 8'h1B) begin
                            esc_state <= 2'd1;
                        end else if (rx == 8'h03) begin
                            line_len <= 7'd0;
                            greeted  <= 1'b1;
                            start_ui(UI_CTRLC, RET_IDLE);
                        end else if (rx == 8'h08 || rx == 8'h7F) begin
                            if (line_len != 7'd0) begin
                                line_len <= line_len - 7'd1;
                                start_ui(UI_BS, RET_IDLE);
                            end
                        end else if (rx == 8'h0D || (rx == 8'h0A && !last_cr)) begin
                            last_cr <= (rx == 8'h0D);
                            if (line_len == 7'd0) begin
                                if (!greeted) begin
                                    greeted <= 1'b1;
                                    start_ui(UI_BANNER, RET_IDLE);
                                end else begin
                                    start_ui(UI_CRLF_PR, RET_IDLE);
                                end
                            end else begin
                                greeted <= 1'b1;
                                rd_idx  <= 7'd1;
                                start_ui(UI_CRLF, RET_SLASH);
                            end
                        end else if (rx == 8'h0A && last_cr) begin
                            last_cr <= 1'b0;
                        end else if (rx >= 8'h20 && rx <= 8'h7E) begin
                            greeted <= 1'b1;
                            if (line_len < 7'd126) begin
                                lbuf_we  <= 1'b1;
                                lbuf_wa  <= line_len + 7'd1;
                                lbuf_wd  <= {8'd0, rx};
                                line_len <= line_len + 7'd1;
                                tx       <= rx;
                                tx_valid <= 1'b1;
                            end
                        end
                    end
                end else if (dtr_pend && !tx_valid && !have_hi && !boot_armed && esc_state == 2'd0) begin
                    if (tick_boot) begin
                        dtr_cnt <= dtr_cnt + 6'd1;
                        if (dtr_cnt == DTR_TICKS) begin
                            dtr_pend     <= 1'b0;
                            greeted      <= 1'b1;
                            ascii_active <= 1'b1;
                            idle_cnt     <= 3'd0;
                            nudged       <= 1'b0;
                            line_len     <= 7'd0;
                            start_ui(UI_BANNER, RET_IDLE);
                        end
                    end
                end else if (ascii_active && !nudged && !tx_valid && !have_hi && !boot_armed && esc_state == 2'd0) begin
                    if (tick_idle) begin
                        idle_cnt <= idle_cnt + 3'd1;
                        if (idle_cnt == 3'd7) begin
                            nudged      <= 1'b1;
                            nudge       <= 1'b1;
                            idle_cnt    <= 3'd0;
                            restore_idx <= 7'd1;
                            start_ui(UI_NUDGE, (line_len != 7'd0) ? RET_RESTORE : RET_IDLE);
                        end
                    end
                end
            end

            // Unified flash streamer: UI_BASE NUL-terminated strings + VOCAB_BASE detokenizer
            S_STR_START: if (ready && !tok_valid) begin
                fl_start <= 1'b1;
                fl_addr  <= str_is_detok ? (VOCAB_BASE + {10'd0, next_tok, 4'd0})
                                         : (UI_BASE + {15'd0, str_off});
                wait_n   <= 2'd0;
                bidx     <= 4'd0;
                nib_hi   <= 1'b0;
                state    <= S_STR_WAIT;
            end
            S_STR_WAIT: if (!fl_start) begin
                if (wait_n == 2'd1) begin
                    wait_n <= 2'd0;
                    state  <= S_STR_RUN;
                end else wait_n <= wait_n + 2'd1;
            end
            S_STR_RUN: if (fl_pop) begin
                if (!nib_hi) begin
                    hi_nib <= fl_data;
                    nib_hi <= 1'b1;
                end else begin
                    nib_hi <= 1'b0;
                    if (str_is_detok) begin
                        if (bidx == 4'd0) begin
                            piece_len <= fl_byte[3:0];
                            bidx      <= 4'd1;
                            if (fl_byte == 8'd0) state <= S_NEXT_TOK;
                        end else begin
                            if (printed_any || fl_byte != 8'h20) begin
                                printed_any <= 1'b1;
                                tx          <= fl_byte;
                                tx_valid    <= 1'b1;
                            end
                            if (bidx == piece_len) state <= S_NEXT_TOK;
                            else bidx <= bidx + 4'd1;
                        end
                    end else begin
                        case (fl_byte)
                            8'h00: case (str_ret)
                                RET_SLASH:   begin rd_idx <= 7'd1; state <= S_SLASH_R; end
                                RET_NEXT:    state <= S_NEXT_TOK;
                                RET_RESTORE: begin restore_idx <= 7'd1; state <= S_RESTORE_R; end
                                RET_BOOT:    begin boot_cnt <= 2'd0; state <= S_BOOT_DELAY; end
                                default:     state <= S_IDLE;
                            endcase
                            8'h01: if (q_tens != 4'd0) begin tx <= {4'h3, q_tens}; tx_valid <= 1'b1; end
                            8'h02: begin tx <= {4'h3, q_ones}; tx_valid <= 1'b1; end
                            8'h03: if (!(q_tens == 4'd0 && q_ones == 4'd1)) begin tx <= "s"; tx_valid <= 1'b1; end
                            8'h04: if (b_tens != 4'd0) begin tx <= {4'h3, b_tens}; tx_valid <= 1'b1; end
                            8'h05: begin tx <= {4'h3, b_ones}; tx_valid <= 1'b1; end
                            8'h06: if (!(b_tens == 4'd0 && b_ones == 4'd1)) begin tx <= "s"; tx_valid <= 1'b1; end
                            default: begin tx <= fl_byte; tx_valid <= 1'b1; end
                        endcase
                    end
                end
            end

            // Check whether input starts with '/'
            S_SLASH_R: state <= S_SLASH_CHK;
            S_SLASH_CHK: begin
                if (rd_idx == 7'd1) begin
                    if (lbuf_q[7:0] == "/") begin
                        if (line_len >= 7'd2) begin
                            rd_idx <= 7'd2;
                            state  <= S_SLASH_R;
                        end else begin
                            line_len <= 7'd0;
                            start_ui(UI_HELP, RET_IDLE);
                        end
                    end else begin
                        state <= S_NORM_INIT;
                    end
                end else begin
                    line_len <= 7'd0;
                    case (lbuf_q[7:0])
                        "r", "R": begin
                            forget <= 1'b1;
                            q_tens <= 0; q_ones <= 0; b_tens <= 0; b_ones <= 0;
                            start_ui(UI_RESET, RET_IDLE);
                        end
                        "f", "F": begin
                            adaptive <= 1'b0;
                            start_ui(UI_FULL, RET_IDLE);
                        end
                        "a", "A": begin
                            adaptive <= 1'b1;
                            start_ui(UI_ADAPT, RET_IDLE);
                        end
                        "b", "B": begin
                            start_ui(UI_BOOT, RET_BOOT);
                        end
                        "n", "N": begin
                            line_len <= line_len;
                            rd_idx   <= 7'd3;
                            state    <= S_NOISE_SCAN;
                        end
                        default: start_ui(UI_HELP, RET_IDLE);
                    endcase
                end
            end

            S_NOISE_SCAN: begin
                if (rd_idx > line_len) begin
                    line_len <= 7'd0;
                    start_ui(jitter_cfg == 2'd0 ? UI_N0 : jitter_cfg == 2'd1 ? UI_N1 : UI_N2, RET_IDLE);
                end else begin
                    state <= S_NOISE_WAIT;
                end
            end
            S_NOISE_WAIT: begin
                if (lbuf_q[7:0] == "0" || lbuf_q[7:0] == "1" || lbuf_q[7:0] == "2") begin
                    jitter_cfg <= lbuf_q[1:0];
                    line_len   <= 7'd0;
                    start_ui(lbuf_q[1:0] == 2'd0 ? UI_N0 : lbuf_q[1:0] == 2'd1 ? UI_N1 : UI_N2, RET_IDLE);
                end else begin
                    rd_idx <= rd_idx + 7'd1;
                    state  <= S_NOISE_SCAN;
                end
            end

            // In-place normalizer matching clean_duck_text(text.lower())
            S_NORM_INIT: begin
                lbuf_we <= 1'b1;
                lbuf_wa <= 7'd0;
                lbuf_wd <= 16'h0020;
                rd_idx  <= 7'd1;
                wr_idx  <= 7'd1;
                prev_sp <= 1'b0;
                state   <= S_NORM_R;
            end
            S_NORM_R: if (!lbuf_we) begin
                if (rd_idx > line_len) begin
                    if (wr_idx == 7'd1 || (wr_idx == 7'd2 && prev_sp)) begin
                        line_len <= 7'd0;
                        start_ui(UI_PROMPT, RET_IDLE);
                    end else begin
                        total_len <= prev_sp ? (wr_idx - 7'd1) : wr_idx;
                        pos       <= 7'd0;
                        user_toks <= 7'd0;
                        state     <= S_FEED_BOS;
                    end
                end else begin
                    state <= S_NORM_W;
                end
            end
            S_NORM_W: begin
                if (keep_ch) begin
                    if (norm_ch == 8'h20) begin
                        if (wr_idx != 7'd1 && !prev_sp) begin
                            lbuf_we <= 1'b1;
                            lbuf_wa <= wr_idx;
                            lbuf_wd <= 16'h0020;
                            wr_idx  <= wr_idx + 7'd1;
                            prev_sp <= 1'b1;
                        end
                    end else begin
                        lbuf_we <= 1'b1;
                        lbuf_wa <= wr_idx;
                        lbuf_wd <= {8'd0, norm_ch};
                        wr_idx  <= wr_idx + 7'd1;
                        prev_sp <= 1'b0;
                    end
                end
                rd_idx <= rd_idx + 7'd1;
                state  <= S_NORM_R;
            end

            // Feed BOS, USER into duck_brain
            S_FEED_BOS: if (ready && !tok_valid) begin
                tok <= BOS; think <= 1'b0; tok_valid <= 1'b1;
                state <= S_FEED_USER;
            end
            S_FEED_USER: if (ready && !tok_valid) begin
                tok <= USER; think <= 1'b0; tok_valid <= 1'b1;
                state <= S_TOK_START;
            end

            // Greedy longest-match tokenizer scanning VOCAB_BASE + 0x300 (tokens 48..767)
            S_TOK_START: if (ready && !tok_valid) begin
                if (pos >= total_len || user_toks >= 7'd96) begin
                    state <= S_FEED_DOC;
                end else begin
                    fl_start <= 1'b1;
                    fl_addr  <= VOCAB_BASE + 24'h000300;
                    wait_n   <= 2'd0;
                    cur_tok  <= SPECIALS;
                    bidx     <= 4'd0;
                    nib_hi   <= 1'b0;
                    best_len <= 4'd0;
                    best_tok <= SPECIALS;
                    match_ok <= 1'b0;
                    state    <= S_TOK_WAIT;
                end
            end
            S_TOK_WAIT: if (!fl_start) begin
                if (wait_n == 2'd1) begin
                    wait_n <= 2'd0;
                    state  <= S_TOK_SCAN;
                end else wait_n <= wait_n + 2'd1;
            end
            S_TOK_SCAN: if (fl_pop) begin
                if (!nib_hi) begin
                    hi_nib <= fl_data;
                    nib_hi <= 1'b1;
                end else begin
                    nib_hi <= 1'b0;
                    if (bidx == 4'd0) begin
                        piece_len <= fl_byte[3:0];
                        match_ok  <= (fl_byte != 8'd0) && (fl_byte <= rem_len);
                        bidx      <= 4'd1;
                    end else begin
                        if (!char_ok) match_ok <= 1'b0;
                        if (bidx == 4'd15) begin
                            if (beat_best) begin
                                best_len <= piece_len;
                                best_tok <= cur_tok;
                            end
                            bidx <= 4'd0;
                            if (cur_tok == VOCAB - 10'd1) begin
                                best_tok <= win_tok;
                                pos      <= pos + step_len;
                                state    <= S_TOK_FEED;
                            end else begin
                                cur_tok <= cur_tok + 10'd1;
                            end
                        end else begin
                            bidx <= bidx + 4'd1;
                        end
                    end
                end
            end
            S_TOK_FEED: if (ready && !tok_valid) begin
                tok       <= best_tok;
                think     <= 1'b0;
                tok_valid <= 1'b1;
                user_toks <= user_toks + 7'd1;
                state     <= S_TOK_START;
            end

            // Launch reply generation
            S_FEED_DOC: if (ready && !tok_valid) begin
                tok         <= DOC;
                think       <= 1'b1;
                tok_valid   <= 1'b1;
                said        <= 6'd0;
                bin_mode    <= 1'b0;
                printed_any <= 1'b0;
                was_bye     <= 1'b0;
                state       <= S_RUN;
            end

            // Wait for duck_brain token output
            S_RUN: if (out_valid) begin
                next_tok <= out_tok;
                loops_r  <= out_loops;
                if (bin_mode) begin
                    state <= S_BIN_S1;
                end else if (said == 6'd0) begin
                    first     <= 1'b1;
                    react_tok <= out_tok;
                    was_bye   <= (out_tok == T_BYE);
                    if (out_tok == T_AHA) begin
                        if (b_ones == 4'd9) begin
                            if (b_tens != 4'd9) begin b_tens <= b_tens + 4'd1; b_ones <= 4'd0; end
                        end else b_ones <= b_ones + 4'd1;
                    end
                    if (out_tok != BOS && out_tok != T_GREET && out_tok != T_BYE &&
                        out_tok != T_THANKS && out_tok != T_COMPL && out_tok != T_AHA) begin
                        if (q_ones == 4'd9) begin
                            if (q_tens != 4'd9) begin q_tens <= q_tens + 4'd1; q_ones <= 4'd0; end
                        end else q_ones <= q_ones + 4'd1;
                    end
                    state <= S_FACE_GO;
                end else if (out_tok == BOS || said == LIMIT) begin
                    state <= S_END_CRLF;
                end else if (out_tok < SPECIALS) begin
                    state <= S_NEXT_TOK;
                end else begin
                    str_is_detok <= 1'b1;
                    state        <= S_STR_START;
                end
            end

            // 1 cycle after react_tok latches so tok_mood reflects the new reaction
            S_FACE_GO: start_ui({3'd0, tok_mood, 3'd0}, RET_NEXT);

            // Binary reply: 2 bytes with loop count packed into bits [5:3] of byte 0
            S_BIN_S1: if (!tx_valid) begin
                if (said == LIMIT) next_tok <= BOS;
                tx       <= {2'b10, loops_r, (said == LIMIT ? 3'd0 : next_tok[9:7])};
                tx_valid <= 1'b1;
                state    <= S_BIN_S2;
            end
            S_BIN_S2: if (!tx_valid) begin
                tx       <= {1'b0, next_tok[6:0]};
                tx_valid <= 1'b1;
                state    <= S_NEXT_TOK;
            end

            // Launch next autoregressive token (or finish turn)
            S_NEXT_TOK: if (is_last) begin
                if (bin_mode) state <= S_IDLE;
                else state <= S_END_CRLF;
            end else if (ready && !tok_valid) begin
                tok       <= next_tok;
                think     <= 1'b1;
                tok_valid <= 1'b1;
                if (bin_mode && said == 6'd0) begin
                    first     <= 1'b1;
                    react_tok <= next_tok;
                end
                said  <= said + 6'd1;
                state <= S_RUN;
            end

            S_END_CRLF: begin
                line_len <= 7'd0;
                start_ui(was_bye ? UI_STATS : UI_CRLF_PR, RET_IDLE);
            end

            // Restore partially typed line after silence nudge
            S_RESTORE_R: begin
                if (restore_idx > line_len) state <= S_IDLE;
                else state <= S_RESTORE_W;
            end
            S_RESTORE_W: if (!tx_valid) begin
                tx          <= lbuf_q[7:0];
                tx_valid    <= 1'b1;
                restore_idx <= restore_idx + 7'd1;
                state       <= S_RESTORE_R;
            end

            // Wait ~12-16 ms so USB TX FIFO flushes "[bootloader]\r\n" before SB_WARMBOOT
            S_BOOT_DELAY: if (tick_boot) begin
                boot_cnt <= boot_cnt + 2'd1;
                if (boot_cnt == 2'd3) go_boot <= 1'b1;
            end

            default: state <= S_IDLE;
        endcase

        if (rst) begin
            state        <= S_IDLE;
            str_off      <= 9'd0;
            str_ret      <= RET_IDLE;
            str_is_detok <= 1'b0;
            esc_state    <= 2'd0;
            last_cr      <= 1'b0;
            have_hi      <= 1'b0;
            boot_armed   <= 1'b0;
            bin_mode     <= 1'b0;
            ascii_active <= 1'b0;
            greeted      <= 1'b0;
            nudged       <= 1'b0;
            jitter_cfg   <= 2'd1;
            adaptive     <= 1'b1;
            said         <= 6'd0;
            line_len     <= 7'd0;
            tx_valid     <= 1'b0;
            tok_valid    <= 1'b0;
            forget       <= 1'b0;
            first        <= 1'b0;
            nudge        <= 1'b0;
            lbuf_we      <= 1'b0;
            fl_start     <= 1'b0;
            go_boot      <= 1'b0;
            q_tens       <= 4'd0;
            q_ones       <= 4'd0;
            b_tens       <= 4'd0;
            b_ones       <= 4'd0;
            idle_cnt     <= 3'd0;
            boot_cnt     <= 2'd0;
            dtr_sync     <= 3'd0;
            dtr_pend     <= 1'b0;
            dtr_cnt      <= 6'd0;
        end
    end
endmodule
