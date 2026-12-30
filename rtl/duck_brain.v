// Duck BX Looped-MoE transformer. Must match model/duck_fixed.py bit for bit.
//
// 32/32 BRAM layout (iCE40LP8K, power-of-2 dims d=128, kv=64, ff=512, ctx=192):
//   kv [0:6143]  (24 BRAMs)  K at [0..3071], V at [3072..6143], slot << 4
//   xm [0:255]   (1 BRAM)    x at [0..127], x+bias at [128..255]
//   x0m [0:255]  (1 BRAM)    x0 (prelude out) at [0..127], shared ASCII lbuf at [128..255]
//   hm [0:255]   (1 BRAM)    3 history vecs + h, packed 2xINT8 pairs
//   fm [0:255]   (1 BRAM)    ff=512 FFN activations or attn out, packed 2xINT8 pairs
//   sm [0:255]   (1 BRAM)    scores [0..191], router_bias [200..213], qm [240..255]
//   idm [0:255]  (1 BRAM)    {typed, token_id}
//   expt [0:255] (1 BRAM)    exp lookup table
//   rsq [0:255]  (1 BRAM)    rsqrt lookup table
//
// Quad-SPI 4-bit stream = 2 ternary weights per clock in S_MRUN.
module duck_brain #(
    parameter EMBED_BASE      = 24'h053000,
    parameter STREAM_BASE     = 24'h06B000,
    parameter LOOP_PARAM_BASE = 24'h078000,
    parameter CORE_MAT_BASE   = 24'h079000,
    parameter CODA_BASE       = 24'h07B000,
    parameter EXPERT_BASE     = 24'h08C000,
    parameter TABLES          = "rtl/"
) (
    input  wire        clk,
    input  wire        rst,          // also forgets the conversation
    input  wire        tok_valid,
    input  wire [9:0]  tok,
    input  wire        think,
    input  wire        adaptive,
    input  wire        allow_halt,
    input  wire [1:0]  jitter,       // 0: none, 1: below 64/64, 2: below 128/64
    input  wire        no_repeat,    // suppress last 4 vocab picks (-1024) and 4x jitter
    input  wire        stir,
    output wire        ready,
    output reg         out_valid,
    output reg  [9:0]  out_tok,
    output reg  [2:0]  out_loops,
    output reg         fl_start,
    output reg  [23:0] fl_addr,
    input  wire        fl_valid,
    input  wire [3:0]  fl_data,
    output wire        fl_pop,
    // Shared ASCII line buffer port mapped to x0m[128:255] while ready
    input  wire        lbuf_we,
    input  wire [6:0]  lbuf_addr,
    input  wire [15:0] lbuf_wd,
    output wire [15:0] lbuf_q
);
    localparam CTX = 192, VOCAB = 768, EXPERTS = 14, LOOPS = 4, USER = 1, DOC = 2;

    // ---- 32 BRAMs
    reg [15:0] kv   [0:6143];
    reg [15:0] xm   [0:255];
    reg [15:0] x0m  [0:255];
    reg [15:0] hm   [0:255];
    reg [15:0] fm   [0:255];
    reg [15:0] sm   [0:255];
    reg [10:0] idm  [0:255];
    reg [8:0]  expt [0:255];
    reg [15:0] rsq  [0:255];
    initial begin
        $readmemh({TABLES, "duck_exp.hex"}, expt);
        $readmemh({TABLES, "duck_rsqrt.hex"}, rsq);
    end

    reg  [12:0] kv_ra, kv_wa;   reg [15:0] kv_q, kv_wd;          reg kv_we;
    reg  [7:0]  xm_ra, xm_wa;   reg signed [15:0] xm_q, xm_wd;   reg xm_we;
    reg  [7:0]  x0m_ra, x0m_wa; reg signed [15:0] x0m_q, x0m_wd; reg x0m_we;
    reg  [7:0]  hm_ra, hm_wa;   reg [15:0] hm_q, hm_wd;          reg hm_we;
    reg  [7:0]  fm_ra, fm_wa;   reg [15:0] fm_q, fm_wd;          reg fm_we;
    reg  [7:0]  sm_ra, sm_wa;   reg signed [15:0] sm_q, sm_wd;   reg sm_we;
    reg  [7:0]  id_ra;          reg [10:0] id_q;                 reg id_we;
    reg  [8:0]  exp_q;          reg [15:0] rsq_q;
    wire [7:0]  exp_ra;
    assign lbuf_q = x0m_q;

    always @(posedge clk) begin
        if (kv_we)  kv[kv_wa]   <= kv_wd;
        if (xm_we)  xm[xm_wa]   <= xm_wd;
        if (x0m_we) x0m[x0m_wa] <= x0m_wd;
        if (hm_we)  hm[hm_wa]   <= hm_wd;
        if (fm_we)  fm[fm_wa]   <= fm_wd;
        if (sm_we)  sm[sm_wa]   <= sm_wd;
        if (id_we)  idm[cur]    <= {typing, t0};
        kv_q  <= kv[kv_ra];
        xm_q  <= xm[xm_ra];
        x0m_q <= x0m[x0m_ra];
        hm_q  <= hm[hm_ra];
        fm_q  <= fm[fm_ra];
        sm_q  <= sm[sm_ra];
        id_q  <= idm[id_ra];
        exp_q <= expt[exp_ra];
        rsq_q <= rsq[sum[7:0]];
    end

    // ---- stages & phases
    localparam ST_PRE = 0, ST_CORE = 1, ST_CODA = 2;
    localparam P_EMBED = 0, P_NORM_E = 1, P_KV = 2, P_NORM_A = 3, P_CTEMP = 4,
               P_Q = 5, P_ATT = 6, P_O = 7, P_NORM_F = 8, P_RBIAS = 9,
               P_ROUTER = 10, P_UP = 11, P_DOWN = 12, P_NORM_HALT = 13,
               P_HALT = 14, P_NORM_OUT = 15, P_COPYQ = 16, P_COPY = 17,
               P_OUT = 18, P_INJ = 19;

    localparam S_IDLE = 0, S_WAITF = 1, S_EMBED = 2, S_PHASE = 3, S_PARAM = 4,
               S_NBIAS = 5, S_NREAD0 = 6, S_NADD = 7, S_NSUM = 8, S_NSHIFT = 9,
               S_NLUT = 10, S_NREAD = 11, S_NMUL = 12, S_NOUT = 13,
               S_MPRIME = 14, S_MRUN = 15, S_MMUL = 16, S_MSTORE = 17, S_MOUT = 18,
               S_AHEAD = 19, S_ADOT = 20, S_AMUL = 21, S_ASTORE = 22,
               S_ASUM = 23, S_ADIV = 24, S_AOUT = 25,
               S_CSTART = 26, S_CDOT = 27, S_CMUL = 28, S_CAND = 29,
               S_INJ = 30, S_HALTB = 31;

    reg [4:0] state;
    reg [4:0] phase;
    reg [1:0] stage;
    reg [1:0] loop_i;
    reg       thinking, adapt_r, halt_ok_r, no_rep_r;
    reg [9:0] rw0, rw1, rw2, rw3;
    reg [1:0] wait_next_phase; // 0: embed, 1: phase

    // ---- conversation state
    reg [9:0] t0, t1, t2;
    reg       v0, v1, v2;
    reg [7:0] cur, count, turn_len;
    reg       typing;
    reg [1:0] hist;
    wire [1:0] hist1 = hist == 0 ? 2 : hist - 1;
    wire [1:0] hist2 = hist1 == 0 ? 2 : hist1 - 1;

    // ---- shared datapath registers
    reg [79:0] par;
    reg [5:0]  need;
    reg [9:0]  i;
    reg [7:0]  j;                  // pair index (2 activations per word)
    reg [1:0]  sub;
    reg [1:0]  wait_n;
    reg [7:0]  pair_lo;
    reg [31:0] core_temp_r;
    reg signed [17:0] acc;
    reg signed [27:0] kvacc;
    reg [37:0] sum;
    reg [4:0]  e;
    reg [15:0] nib;
    reg [7:0]  d, slot;
    reg [1:0]  head;
    reg [4:0]  c;
    reg signed [13:0] dot;
    reg signed [15:0] smax;
    reg signed [21:0] num;
    reg [16:0] den;
    reg [23:0] rem, dvs;
    reg [5:0]  quo;
    reg [2:0]  dc;
    reg        p1, p2;
    reg [3:0]  dim;
    reg signed [3:0] vnib;
    reg [9:0]  b0, b1, b2;
    reg        bv0, bv1, bv2;
    reg signed [23:0] best, best_r, halt_dot;
    reg [3:0]  best_exp;
    reg [15:0] lfsr;
    reg [2:0]  loops_used;

    // ---- shared multiplier
    reg                m_start, m_wide;
    reg  signed [17:0] m_a;
    reg  [15:0]        m_b;
    reg  [4:0]         m_s;
    wire               m_done;
    wire signed [35:0] m_r;
    mulshift mul (.clk(clk), .start(m_start), .a(m_a), .b(m_b), .wide(m_wide), .s(m_s), .done(m_done), .r(m_r));

    function signed [15:0] sat16(input signed [23:0] v);
        sat16 = v > 32767 ? 16'sd32767 : v < -32768 ? -16'sd32768 : v[15:0];
    endfunction
    function signed [7:0] sat8(input signed [35:0] v);
        sat8 = v > 127 ? 8'sd127 : v < -127 ? -8'sd127 : v[7:0];
    endfunction
    function signed [3:0] sat4(input signed [35:0] v);
        sat4 = v > 7 ? 4'sd7 : v < -7 ? -4'sd7 : v[3:0];
    endfunction

    // ---- phase geometry (all powers of 2!)
    wire is_norm = phase == P_NORM_E || phase == P_NORM_A || phase == P_NORM_F || phase == P_NORM_HALT || phase == P_NORM_OUT;
    wire norm_has_bias = phase == P_NORM_A || phase == P_NORM_F;
    wire in_f = phase == P_O || phase == P_DOWN;
    wire [7:0] last_pair = phase == P_O ? 8'd31 : phase == P_DOWN ? 8'd255 : 8'd63;
    wire [9:0] last_row =
        phase == P_Q || phase == P_COPYQ ? 10'd63 :
        phase == P_UP ? 10'd511 :
        phase == P_ROUTER ? (EXPERTS - 1) :
        phase == P_HALT ? 10'd0 :
        phase == P_OUT ? (VOCAB - 1) :
        10'd127;
    wire to_nib = phase == P_KV || phase == P_Q || phase == P_COPYQ;
    wire [1:0] in_hist = sub == 0 ? hist : sub == 1 ? hist1 : hist2;

    assign ready = state == S_IDLE && !tok_valid;
    assign fl_pop = fl_valid && !fl_start && (
        state == S_EMBED || state == S_PARAM || state == S_NBIAS || state == S_MRUN || state == S_HALTB
    );
    wire [79:0] par_next = {par[75:0], fl_data};

    // ---- 2-lane ternary MAC step (2 weights per clock from Quad-SPI)
    wire absent = phase == P_KV && ((sub == 1 && !v1) || (sub == 2 && !v2));
    wire [15:0] xin_pair = absent ? 16'd0 : (in_f ? fm_q : hm_q);
    wire signed [17:0] x_lo = {{10{xin_pair[7]}}, xin_pair[7:0]};
    wire signed [17:0] x_hi = {{10{xin_pair[15]}}, xin_pair[15:8]};
    wire signed [17:0] t0_add = fl_data[3:2] == 2'b01 ? x_lo : fl_data[3:2] == 2'b11 ? -x_lo : 18'sd0;
    wire signed [17:0] t1_add = fl_data[1:0] == 2'b01 ? x_hi : fl_data[1:0] == 2'b11 ? -x_hi : 18'sd0;
    wire [7:0] j_next = (fl_pop && state == S_MRUN) ? (j == last_pair ? 8'd0 : j + 8'd1) : j;

    // ---- attention dot product (4 nibbles per clock from sm[240..255] and kv)
    wire signed [7:0] pr0 = $signed(kv_q[3:0])   * $signed(sm_q[3:0]);
    wire signed [7:0] pr1 = $signed(kv_q[7:4])   * $signed(sm_q[7:4]);
    wire signed [7:0] pr2 = $signed(kv_q[11:8])  * $signed(sm_q[11:8]);
    wire signed [7:0] pr3 = $signed(kv_q[15:12]) * $signed(sm_q[15:12]);
    wire signed [9:0] four = pr0 + pr1 + pr2 + pr3;

    wire [7:0]  reach = head[1] ? turn_len : count;
    wire [12:0] slot16 = {1'b0, slot, 4'b0};
    wire [12:0] cur16  = {1'b0, cur,  4'b0};
    wire [7:0]  slot_prev = slot == 0 ? CTX - 1 : slot - 1;
    wire [7:0]  slot_next = slot == CTX - 1 ? 0 : slot + 1;
    wire signed [15:0] gap = smax - sm_q;
    assign exp_ra = gap > 255 ? 8'd255 : gap[7:0];
    wire [7:0] temp_sel = stage == ST_CORE ? core_temp_r[31 - 8 * head -: 8] : par[31 - 8 * head -: 8];
    wire signed [15:0] att_s = m_r[15:0] - (head == 1 ? {8'b0, d} : head == 3 ? {5'b0, d, 3'b0} : 16'b0);
    wire signed [13:0] wv = $signed({1'b0, exp_q}) * vnib;

    // ---- copy pointer & candidates
    wire m1 = bv0 && v0 && b0 == t0;
    wire m2 = m1 && bv1 && v1 && b1 == t1;
    wire m3 = m2 && bv2 && v2 && b2 == t2;
    wire signed [23:0] copy_s = $signed(m_r[23:0]) + $signed(par[63:48]) - $signed({16'b0, d})
        + (m1 ? $signed(par[47:32]) : 24'sd0)
        + (m2 ? $signed(par[31:16]) : 24'sd0)
        + (m3 ? $signed(par[15:0])  : 24'sd0);
    wire [8:0] noise = jitter == 0 ? 9'd0 :
        no_rep_r ? (jitter == 1 ? {1'b0, lfsr[6:1], 2'b0} : {lfsr[6:0], 2'b0}) :
                   (jitter == 1 ? {3'b0, lfsr[6:1]}       : {2'b0, lfsr[6:0]});
    wire rep_hit = no_rep_r && (phase == P_OUT) && (i != 10'd0) &&
                   (i == rw0 || i == rw1 || i == rw2 || i == rw3);
    wire signed [23:0] cand_s = (phase == P_OUT ? $signed(m_r[23:0]) : copy_s) +
                                $signed({15'b0, noise}) - (rep_hit ? 24'sd1024 : 24'sd0);
    wire [9:0] cand_t = phase == P_OUT ? i : id_q[9:0];
    wire cand = (state == S_MOUT && phase == P_OUT) || (state == S_CAND && id_q[10]);

    // ---- BRAM read addresses (zero conflicts)
    always @* begin
        hm_ra  = is_norm ? 8'd0 : (phase == P_KV ? {in_hist, j_next[5:0]} : {2'd3, j_next[5:0]});
        fm_ra  = j_next;
        xm_ra  = {state == S_NREAD || state == S_NLUT, i[6:0]};
        x0m_ra = (state == S_IDLE) ? {1'b1, lbuf_addr} : {1'b0, i[6:0]};
        id_ra  = slot;
        if (phase == P_ROUTER)
            sm_ra = 8'd200 + {4'b0, i[3:0]};
        else if (state == S_ADOT)
            sm_ra = 8'd240 + {4'b0, head, c[1:0]};
        else if (state == S_CDOT)
            sm_ra = 8'd240 + {4'b0, c[3:0]};
        else
            sm_ra = d;
        if (state == S_ASUM)
            kv_ra = 13'd3072 + slot16 + {7'b0, head, dim[3:2]};
        else if (phase == P_COPY)
            kv_ra = slot16 + {9'b0, c[3:0]};
        else
            kv_ra = slot16 + {7'b0, head, c[1:0]};
    end

    wire [23:0] num_abs = num[21] ? -$signed({{2{num[21]}}, num}) : {2'b0, num};
    wire signed [23:0] y24 = norm_has_bias ? (xm_q + $signed(par[15:0])) : xm_q;
    wire signed [15:0] y = sat16(y24);
    wire signed [23:0] inj24 = $signed({{8{xm_q[15]}}, xm_q}) + $signed({{9{x0m_q[15]}}, x0m_q[15:1]});
    wire signed [3:0]  nib_in = phase == P_KV ? sat4(($signed({{8{kvacc[27]}}, kvacc}) + 36'sd4096) >>> 13) : sat4(m_r);
    wire signed [23:0] r_score = $signed(m_r[23:0]) + $signed(sm_q);
    wire signed [23:0] h_score = halt_dot + $signed(par_next[15:0]);

    always @(posedge clk) begin
        kv_we <= 0; xm_we <= 0; x0m_we <= 0; hm_we <= 0; fm_we <= 0; sm_we <= 0; id_we <= 0;
        m_start <= 0; fl_start <= 0; out_valid <= 0;
        if (state == S_IDLE && lbuf_we) begin
            x0m_we <= 1;
            x0m_wa <= {1'b1, lbuf_addr};
            x0m_wd <= lbuf_wd;
        end
        if (cand) begin
            lfsr <= jitter == 0 ? lfsr : {1'b0, lfsr[15:1]} ^ (lfsr[0] ? 16'hB400 : 16'h0);
            if (cand_s > best) begin best <= cand_s; out_tok <= cand_t; end
        end
        case (state)
            S_IDLE: if (!tok_valid) begin
                if (stir) lfsr <= {1'b0, lfsr[15:1]} ^ (lfsr[0] ? 16'hB400 : 16'h0);
            end else begin
                t0 <= tok; t1 <= t0; t2 <= t1;
                v0 <= 1; v1 <= v0; v2 <= v1;
                cur <= !v0 || cur == CTX - 1 ? 0 : cur + 1;
                hist <= hist == 2 ? 0 : hist + 1;
                if (count != CTX) count <= count + 1;
                turn_len <= tok == USER ? 1 : turn_len == CTX ? CTX : turn_len + 1;
                typing <= tok == USER ? 1 : tok == DOC ? 0 : typing;
                thinking <= think;
                adapt_r <= adaptive;
                halt_ok_r <= allow_halt;
                no_rep_r <= no_repeat;
                id_we <= 1;
                fl_start <= 1;
                fl_addr <= EMBED_BASE + {7'b0, tok, 7'b0};
                wait_next_phase <= 0;
                i <= 0; j <= 0; stage <= ST_PRE; loop_i <= 0; loops_used <= LOOPS;
                need <= 2; phase <= P_EMBED;
                best <= -24'sd8388608;
                state <= S_WAITF;
            end

            S_WAITF: if (!fl_start) begin
                if (wait_n == 1) begin
                    wait_n <= 0;
                    state <= (wait_next_phase == 0) ? S_EMBED : S_PHASE;
                end else wait_n <= wait_n + 1;
            end

            S_EMBED: if (fl_pop) begin
                par <= par_next;
                need <= need - 1;
                if (need == 1) begin
                    need <= 2;
                    xm_we <= 1; xm_wa <= {1'b0, i[6:0]};
                    xm_wd <= {{5{par_next[7]}}, par_next[7:0], 3'b0};
                    i <= i + 1;
                    if (i == 127) begin
                        phase <= P_NORM_E;
                        state <= S_PHASE;
                    end
                end
            end

            S_PHASE: begin
                i <= 0; j <= 0; sub <= 0; acc <= 0; kvacc <= 0; sum <= 0; e <= 0;
                wait_n <= 0; head <= 0; best_r <= -24'sd8388608; best_exp <= 0;
                if (phase == P_INJ) begin
                    state <= S_INJ;
                end else if (is_norm) begin
                    need <= 4;
                    state <= norm_has_bias ? S_NBIAS : S_NREAD0;
                end else if (phase == P_ATT && stage == ST_CORE) begin
                    state <= S_AHEAD;
                end else begin
                    case (phase)
                        P_KV:     need <= 8;   // 4 bytes: kv_m[0..2], pad
                        P_CTEMP:  need <= 8;   // 4 bytes: core_temp[0..3]
                        P_ATT:    need <= 8;   // 4 bytes: temp[0..3]
                        P_RBIAS:  need <= 4;   // 2 bytes per expert bias (14x)
                        P_COPY:   need <= 20;  // 10 bytes: copy_temp(2), copy_bias(2), match(6)
                        default:  need <= 4;   // 2 bytes: scale (m, s)
                    endcase
                    state <= S_PARAM;
                end
            end

            S_PARAM: if (fl_pop) begin
                par <= par_next;
                need <= need - 1;
                if (need == 1) begin
                    if (phase == P_CTEMP) begin
                        core_temp_r <= par_next[31:0];
                        fl_start <= 1; fl_addr <= CORE_MAT_BASE;
                        wait_next_phase <= 1; phase <= P_Q; state <= S_WAITF;
                    end else if (phase == P_RBIAS) begin
                        sm_we <= 1; sm_wa <= 8'd200 + {4'b0, i[3:0]}; sm_wd <= par_next[15:0];
                        need <= 4;
                        i <= i + 1;
                        if (i == EXPERTS - 1) begin
                            fl_start <= 1; fl_addr <= CORE_MAT_BASE + 24'd4100;
                            wait_next_phase <= 1; phase <= P_ROUTER; state <= S_WAITF;
                        end
                    end else if (phase == P_ATT) begin
                        state <= S_AHEAD;
                    end else if (phase == P_COPY) begin
                        state <= S_CSTART;
                    end else begin
                        state <= S_MPRIME;
                    end
                end
            end

            // ---- RMSNorm (with or without flash bias)
            S_NBIAS: if (fl_pop) begin
                par <= par_next;
                need <= need - 1;
                if (need == 1) state <= S_NADD;
            end
            S_NREAD0: state <= S_NADD; // 1 cycle for xm_q[i] when no bias read
            S_NADD: begin
                xm_we <= 1; xm_wa <= {1'b1, i[6:0]}; xm_wd <= y;
                m_a <= y[15] ? -$signed({{2{y[15]}}, y}) : $signed({2'b0, y});
                m_b <= y[15] ? -y : y;
                m_wide <= 1; m_s <= 0; m_start <= 1;
                state <= S_NSUM;
            end
            S_NSUM: if (m_done && !m_start) begin
                sum <= sum + {2'b0, m_r};
                need <= 4;
                i <= i == 127 ? 0 : i + 1;
                state <= i == 127 ? S_NSHIFT : (norm_has_bias ? S_NBIAS : S_NREAD0);
            end
            S_NSHIFT: if (sum[37:8] != 0) begin sum <= sum >> 2; e <= e + 1; end
                      else state <= S_NLUT;
            S_NLUT: begin wait_n <= 0; state <= S_NREAD; end
            S_NREAD: begin wait_n <= wait_n + 1; if (wait_n == 1) begin wait_n <= 0; state <= S_NMUL; end end
            S_NMUL: begin
                m_a <= $signed({{2{xm_q[15]}}, xm_q}); m_b <= rsq_q; m_wide <= 1; m_s <= 10 + e; m_start <= 1;
                state <= S_NOUT;
            end
            S_NOUT: if (m_done && !m_start) begin
                if (!i[0]) begin
                    pair_lo <= sat8(m_r);
                end else begin
                    hm_we <= 1;
                    hm_wa <= {phase == P_NORM_E ? hist : 2'd3, i[6:1]};
                    hm_wd <= {sat8(m_r), pair_lo};
                end
                i <= i + 1;
                state <= S_NREAD;
                if (i == 127) begin
                    if (phase == P_NORM_E) begin
                        fl_start <= 1; fl_addr <= STREAM_BASE;
                        wait_next_phase <= 1; phase <= P_KV; state <= S_WAITF;
                    end else if (phase == P_NORM_A) begin
                        phase <= (stage == ST_CORE) ? P_CTEMP : P_Q;
                        state <= S_PHASE;
                    end else if (phase == P_NORM_F) begin
                        phase <= (stage == ST_CORE) ? P_RBIAS : P_UP;
                        state <= S_PHASE;
                    end else if (phase == P_NORM_HALT) begin
                        fl_start <= 1; fl_addr <= CORE_MAT_BASE + 24'd4550;
                        wait_next_phase <= 1; phase <= P_HALT; state <= S_WAITF;
                    end else begin // P_NORM_OUT
                        phase <= P_COPYQ;
                        state <= S_PHASE;
                    end
                end
            end

            // ---- Residual input injection: x += x0 >>> 1 (loop >= 1)
            S_INJ: if (wait_n == 0) begin
                wait_n <= 1;
            end else begin
                wait_n <= 0;
                xm_we <= 1; xm_wa <= {1'b0, i[6:0]}; xm_wd <= sat16(inj24);
                i <= i + 1;
                if (i == 127) begin
                    fl_start <= 1; fl_addr <= LOOP_PARAM_BASE + {12'b0, loop_i, 10'b0};
                    wait_next_phase <= 1; phase <= P_NORM_A; state <= S_WAITF;
                end
            end

            // ---- 2-lane ternary matrix-vector multiply
            S_MPRIME: begin acc <= 0; state <= S_MRUN; end
            S_MRUN: if (fl_pop) begin
                acc <= acc + t0_add + t1_add;
                if (j == last_pair) begin j <= 0; state <= S_MMUL; end
                else j <= j + 1;
            end
            S_MMUL: begin
                m_a <= acc; m_wide <= 0; m_start <= 1;
                m_b <= {8'b0, phase != P_KV ? par[15:8] : sub == 0 ? par[31:24] : sub == 1 ? par[23:16] : par[15:8]};
                m_s <= phase == P_KV ? 5'd0 : par[4:0];
                state <= (phase == P_OUT) ? S_MSTORE : S_MOUT;
                wait_n <= 0;
            end
            S_MSTORE: if (m_done && !m_start) state <= S_MOUT;
            S_MOUT: if (m_done && !m_start) begin
                state <= S_MPRIME;
                if (phase == P_KV && sub != 3) begin
                    kvacc <= kvacc + m_r[27:0];
                    sub <= sub + 1;
                    if (sub == 2) state <= S_MOUT;
                end else if (phase == P_HALT) begin
                    halt_dot <= m_r[23:0];
                    need <= 4;
                    state <= S_HALTB;
                end else begin
                    sub <= 0; kvacc <= 0;
                    if (phase == P_ROUTER) begin
                        if (i == 0 || r_score > best_r) begin
                            best_r <= r_score;
                            best_exp <= i[3:0];
                        end
                    end
                    if (to_nib) begin
                        nib <= {nib_in, nib[15:4]};
                        kv_wd <= {nib_in, nib[15:4]};
                        sm_wd <= {nib_in, nib[15:4]};
                        sm_wa <= 8'd240 + {4'b0, i[5:2]};
                        sm_we <= (phase != P_KV) && (i[1:0] == 3);
                        kv_we <= (phase == P_KV) && (i[1:0] == 3);
                        kv_wa <= cur16 + (i < 64 ? {3'b0, i[9:2]} : 13'd3072 + {3'b0, i[9:2]} - 13'd16);
                    end
                    if (phase == P_O || phase == P_DOWN) begin
                        xm_we <= 1; xm_wa <= {1'b0, i[6:0]};
                        xm_wd <= sat16($signed({{8{xm_q[15]}}, xm_q}) + $signed(m_r[23:0]));
                        if (phase == P_DOWN && stage == ST_PRE) begin
                            x0m_we <= 1; x0m_wa <= {1'b0, i[6:0]};
                            x0m_wd <= sat16($signed({{8{xm_q[15]}}, xm_q}) + $signed(m_r[23:0]));
                        end
                    end
                    if (phase == P_UP) begin
                        if (!i[0]) begin
                            pair_lo <= m_r[35] ? 8'd0 : sat8(m_r);
                        end else begin
                            fm_we <= 1; fm_wa <= i[8:1];
                            fm_wd <= {m_r[35] ? 8'd0 : sat8(m_r), pair_lo};
                        end
                    end
                    i <= i + 1;
                    if (i == last_row) begin
                        if (phase == P_KV) begin
                            if (!thinking) state <= S_IDLE;
                            else begin phase <= P_NORM_A; state <= S_PHASE; end
                        end else if (phase == P_Q) begin
                            phase <= P_ATT; state <= S_PHASE;
                        end else if (phase == P_O) begin
                            if (stage == ST_CORE) begin
                                fl_start <= 1; fl_addr <= LOOP_PARAM_BASE + {12'b0, loop_i, 10'b0} + 24'd260;
                                wait_next_phase <= 1; phase <= P_NORM_F; state <= S_WAITF;
                            end else begin
                                phase <= P_NORM_F; state <= S_PHASE;
                            end
                        end else if (phase == P_ROUTER) begin
                            fl_start <= 1;
                            fl_addr <= EXPERT_BASE + {5'b0, best_exp_next, 15'b0} + {16'b0, best_exp_next, 4'b0};
                            wait_next_phase <= 1; phase <= P_UP; state <= S_WAITF;
                        end else if (phase == P_UP) begin
                            phase <= P_DOWN; state <= S_PHASE;
                        end else if (phase == P_DOWN) begin
                            if (stage == ST_PRE) begin
                                stage <= ST_CORE; loop_i <= 0;
                                fl_start <= 1; fl_addr <= LOOP_PARAM_BASE;
                                wait_next_phase <= 1; phase <= P_NORM_A; state <= S_WAITF;
                            end else if (stage == ST_CORE) begin
                                if (adapt_r && halt_ok_r && loop_i != 2'd3) begin
                                    phase <= P_NORM_HALT; state <= S_PHASE;
                                end else if (loop_i != 2'd3) begin
                                    loop_i <= loop_i + 1;
                                    phase <= P_INJ; state <= S_PHASE;
                                end else begin
                                    loops_used <= 3'd4;
                                    stage <= ST_CODA;
                                    fl_start <= 1; fl_addr <= CODA_BASE;
                                    wait_next_phase <= 1; phase <= P_NORM_A; state <= S_WAITF;
                                end
                            end else begin // ST_CODA
                                phase <= P_NORM_OUT; state <= S_PHASE;
                            end
                        end else if (phase == P_COPYQ) begin
                            phase <= P_COPY; state <= S_PHASE;
                        end else if (phase == P_OUT) begin
                            if (no_rep_r && jitter != 0) begin
                                rw3 <= rw2;
                                rw2 <= rw1;
                                rw1 <= rw0;
                                rw0 <= (cand_s > best) ? cand_t : out_tok;
                            end
                            out_valid <= 1;
                            out_loops <= loops_used;
                            state <= S_IDLE;
                        end
                    end
                end
            end

            // ---- Read halt_b (2 bytes) and decide early exit
            S_HALTB: if (fl_pop) begin
                par <= par_next;
                need <= need - 1;
                if (need == 1) begin
                    if (h_score > 0) begin
                        loops_used <= {1'b0, loop_i} + 3'd1;
                        stage <= ST_CODA;
                        fl_start <= 1; fl_addr <= CODA_BASE;
                        wait_next_phase <= 1; phase <= P_NORM_A; state <= S_WAITF;
                    end else begin
                        loop_i <= loop_i + 1;
                        phase <= P_INJ; state <= S_PHASE;
                    end
                end
            end

            // ---- attention: 4 heads x 16 dims (4 nibbles/clk)
            S_AHEAD: begin
                d <= 0; slot <= cur; c <= 0; dot <= 0; smax <= -16'sd32768;
                state <= S_ADOT;
            end
            S_ADOT: begin
                c <= c + 1;
                if (c != 0) dot <= dot + four;
                if (c == 4) state <= S_AMUL;
            end
            S_AMUL: begin
                m_a <= {{4{dot[13]}}, dot}; m_b <= {8'b0, temp_sel}; m_wide <= 0; m_s <= 7; m_start <= 1;
                state <= S_ASTORE;
            end
            S_ASTORE: if (sm_we) begin
                c <= 0; dot <= 0;
                d <= d + 1; slot <= slot_prev;
                state <= S_ADOT;
                if (d + 8'd1 == reach) begin
                    d <= 0; slot <= cur; dim <= 0; num <= 0; den <= 0; p1 <= 0; p2 <= 0; dc <= 0;
                    state <= S_ASUM;
                end
            end else if (m_done && !m_start) begin
                sm_we <= 1; sm_wa <= d; sm_wd <= att_s;
                if (att_s > smax) smax <= att_s;
            end
            S_ASUM: begin
                p1 <= d != reach;
                p2 <= p1;
                if (d != reach) begin d <= d + 1; slot <= slot_prev; end
                vnib <= kv_q[{dim[1:0], 2'b0} +: 4];
                if (p2) begin
                    num <= num + wv;
                    if (dim == 0) den <= den + exp_q;
                end
                if (d == reach && !p1 && !p2) begin dc <= 0; state <= S_ADIV; end
            end
            S_ADIV: begin
                dc <= dc + 1;
                if (dc == 0) begin rem <= (num_abs << 3) + den[16:1]; dvs <= {2'b0, den, 5'b0}; quo <= 0; end
                else begin
                    if (rem >= dvs) rem <= rem - dvs;
                    quo <= {quo[4:0], rem >= dvs};
                    dvs <= dvs >> 1;
                    if (dc == 6) state <= S_AOUT;
                end
            end
            S_AOUT: begin
                if (!dim[0]) begin
                    pair_lo <= num[21] ? -{2'b0, quo} : {2'b0, quo};
                end else begin
                    fm_we <= 1; fm_wa <= {2'b0, head, dim[3:1]};
                    fm_wd <= {num[21] ? -{2'b0, quo} : {2'b0, quo}, pair_lo};
                end
                num <= 0; d <= 0; slot <= cur; dim <= dim + 1;
                state <= S_ASUM;
                if (dim == 15) begin
                    head <= head + 1;
                    state <= S_AHEAD;
                    if (head == 3) begin
                        if (stage == ST_CORE) begin
                            fl_start <= 1; fl_addr <= CORE_MAT_BASE + 24'd2050;
                            wait_next_phase <= 1; phase <= P_O; state <= S_WAITF;
                        end else begin
                            phase <= P_O; state <= S_PHASE;
                        end
                    end
                end
            end

            // ---- copy pointer (typed user tokens oldest first)
            S_CSTART: begin
                d <= count - 1;
                slot <= count != CTX ? 0 : cur == CTX - 1 ? 0 : cur + 1;
                bv0 <= 0; bv1 <= 0; bv2 <= 0; c <= 0; dot <= 0;
                state <= S_CDOT;
            end
            S_CDOT: begin
                c <= c + 1;
                if (c != 0) dot <= dot + four;
                if (c == 16) state <= S_CMUL;
            end
            S_CMUL: if (m_start) state <= S_CMUL;
                else if (wait_n == 0) begin
                    m_a <= {{4{dot[13]}}, dot}; m_b <= {8'b0, par[79:72]}; m_wide <= 0; m_s <= par[68:64]; m_start <= 1;
                    wait_n <= 1;
                end else if (m_done) begin wait_n <= 0; state <= S_CAND; end
            S_CAND: begin
                b0 <= id_q[9:0]; b1 <= b0; b2 <= b1;
                bv0 <= 1; bv1 <= bv0; bv2 <= bv1;
                d <= d - 1; slot <= slot_next; c <= 0; dot <= 0;
                state <= S_CDOT;
                if (d == 0) begin phase <= P_OUT; state <= S_PHASE; end
            end

            default: state <= S_IDLE;
        endcase
        if (rst) begin
            state <= S_IDLE; v0 <= 0; v1 <= 0; v2 <= 0; count <= 0; turn_len <= 0;
            typing <= 0; cur <= 0; hist <= 0; wait_n <= 0; lfsr <= 16'hACE1;
            p1 <= 0; p2 <= 0; loops_used <= LOOPS; out_loops <= LOOPS;
            no_rep_r <= 0; rw0 <= 0; rw1 <= 0; rw2 <= 0; rw3 <= 0;
        end
    end

    // Handle last router expert update combinationally for immediate flash seek
    wire [3:0] best_exp_next = (i == 0 || r_score > best_r) ? i[3:0] : best_exp;
endmodule
