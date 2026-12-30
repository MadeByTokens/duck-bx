// Duck BX eye LED: 5 moods from model/duck_persona.py (MOODS).
// Combinational lookup from duck_moods.hex so Yosys never infers a 33rd BRAM.
// Exports tick_idle / tick_boot pulses so duck_terminal reuses this timer.
module duck_mood_led #(
    parameter TABLES        = "rtl/",
    parameter IDLE_TICK_BIT = 24,  // 2^25 / 16 MHz = 2.097 s
    parameter BOOT_TICK_BIT = 15   // 2^16 / 16 MHz = 4.096 ms
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       first,       // pulse on new reply: tok holds its reaction
    input  wire       nudge,       // pulse on silence timeout -> WAITING
    input  wire [9:0] tok,
    input  wire       thinking,
    output reg  [2:0] mood,
    output wire [2:0] tok_mood,
    output wire       tick_idle,
    output wire       tick_boot,
    output reg        led
);
    localparam DEADPAN   = 3'd0;
    localparam SKEPTICAL = 3'd1;
    localparam SMUG      = 3'd2;
    localparam ALERT     = 3'd3;
    localparam WAITING   = 3'd4;

    reg [3:0] moods [0:63];
    initial $readmemh({TABLES, "duck_moods.hex"}, moods);

    assign tok_mood = (tok < 10'd64) ? moods[tok[5:0]][2:0] : DEADPAN;

    reg [25:0] t;                  // 4.2 s at 16 MHz
    wire [7:0] ramp = t[25] ? ~t[24:17] : t[24:17];
    wire [3:0] step = t[24:21];    // 131 ms each, repeating every 2.1 s
    assign tick_idle = &t[IDLE_TICK_BIT:0];
    assign tick_boot = &t[BOOT_TICK_BIT:0];

    always @(posedge clk) begin
        t <= t + 1;
        if (first) begin
            mood <= tok_mood;
            t <= 0;
        end else if (nudge) begin
            mood <= WAITING;
            t <= 0;
        end
        if (rst) begin
            mood <= DEADPAN;
            t <= 0;
        end
        if (thinking)
            led <= t[19];                                    // active thinking flicker
        else case (mood)
            SKEPTICAL: led <= (step == 4'd0 || step == 4'd2);// double eyebrow blink
            SMUG:      led <= t[20] && !t[23];               // quick celebratory bursts
            ALERT:     led <= !(step == 4'd3 || step == 4'd4 || step == 4'd9); // urgent glare
            WAITING:   led <= t[7:0] < {2'b0, ramp[7:2]};    // slow dim breathing PWM
            default:   led <= (step == 4'd0);                // DEADPAN: single calm blip
        endcase
    end
endmodule
