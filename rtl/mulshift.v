// Serial (a * b + half) >> s, for signed a and unsigned b.
module mulshift (
    input  wire               clk,
    input  wire               start,
    input  wire signed [17:0] a,
    input  wire        [15:0] b,
    input  wire               wide,   // use all 16 bits of b, or only the low 8
    input  wire        [4:0]  s,
    output wire               done,   // r is valid from this cycle until the next start
    output wire signed [35:0] r
);
    reg signed [35:0] p;
    reg signed [17:0] ar;
    reg [15:0] br;
    reg [4:0]  n, sr;
    reg        last, busy;
    initial busy = 0;
    assign done = !busy && !start;
    assign r = p + $signed({35'b0, last});
    always @(posedge clk)
        if (start) begin
            p <= 0; last <= 0; ar <= a; sr <= s; busy <= 1;
            br <= wide ? b : {b[7:0], 8'b0};
            n <= wide ? 16 : 8;
        end else if (n != 0) begin
            p <= (p <<< 1) + (br[15] ? {{18{ar[17]}}, ar} : 36'sd0);
            br <= br << 1;
            n <= n - 1;
            if (n == 1 && sr == 0) busy <= 0;
        end else if (sr != 0) begin
            {p, last} <= {p[35], p};
            sr <= sr - 1;
            if (sr == 1) busy <= 0;
        end
endmodule
