// Streams the SPI flash four bits per clock (Quad Output Fast Read, 0x6B).
// Requires QE=1 in flash status registers (verified read-only via ./duck.sh probe).
// The pad logic raises SCK in the second half of each cycle where sck_en = 1.
module duck_flash_reader (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,       // pulse: begin reading at addr (aborts the current read)
    input  wire [23:0] addr,
    output wire        valid,       // four bits are available
    output wire [3:0]  data,        // high nibble first: data[3:2] = even weight, data[1:0] = odd weight
    input  wire        pop,
    output reg         cs_n,
    output wire        sck_en,
    output wire        io0_out,
    output wire        io_oe,       // high during WAKE/CMD (IO0=io0_out, IO2=IO3=1); low during READ
    input  wire [3:0]  io_in        // {IO3, IO2, IO1, IO0}, sampled at the clock edge
);
    localparam WAKE = 0, REST = 1, IDLE = 2, GAP = 3, CMD = 4, READ = 5;
    reg [2:0]  state;
    reg [9:0]  cnt;
    reg [31:0] sh;
    reg [23:0] pending;
    reg        want;

    // Small buffer, because data arrives two cycles after its clock pulse.
    reg [3:0] buffer [0:7];
    reg [2:0] wp, rp;
    reg [3:0] used;                 // stored or on the way
    reg [1:0] flight;               // pulses whose data has not been stored yet
    wire      pulse = state == READ && used < 8;
    assign valid = state == READ && !want && (wp != rp || (used == 8 && flight == 0));
    assign data = buffer[rp];
    assign sck_en = pulse || state == CMD || (state == WAKE && !cs_n);
    assign io0_out = sh[31];
    // Release IO0..IO3 during dummy clocks (cnt < 7) and READ so flash drives the bus.
    assign io_oe = state != READ && !(state == CMD && cnt < 7);

    always @(posedge clk) begin
        flight <= {flight[0], pulse};
        if (flight[0]) begin
            buffer[wp] <= io_in;
            wp <= wp + 1;
        end
        if (pop) rp <= rp + 1;
        used <= used + {3'b0, pulse} - {3'b0, pop};
        if (start) begin
            want <= 1;
            pending <= addr;
        end
        case (state)
            WAKE: begin             // release flash from deep power-down (0xAB)
                cs_n <= 0;
                if (!cs_n) begin
                    sh <= sh << 1;
                    cnt <= cnt + 1;
                    if (cnt == 7) begin cs_n <= 1; cnt <= 0; state <= REST; end
                end
            end
            REST: begin cnt <= cnt + 1; if (&cnt) state <= IDLE; end  // 64 us at 16 MHz
            IDLE: if (want) begin cnt <= 0; state <= GAP; end
            GAP: begin              // chip select high between commands
                cs_n <= 1;
                cnt <= cnt + 1;
                if (cnt == 3) begin
                    want <= start;
                    cs_n <= 0;
                    sh <= {8'h6B, pending};
                    cnt <= 38;      // 8 cmd + 24 addr + 7 dummy clocks; first READ pulse is 8th dummy
                    state <= CMD;
                    wp <= 0; rp <= 0; used <= 0; flight <= 0;
                end
            end
            CMD: begin
                sh <= sh << 1;
                cnt <= cnt - 1;
                if (cnt == 0) state <= READ;
            end
            READ: if (want) begin cnt <= 0; state <= GAP; end
            default: state <= IDLE;
        endcase
        if (rst) begin
            state <= WAKE; cs_n <= 1; cnt <= 0; want <= 0; sh <= 32'hAB000000;
            wp <= 0; rp <= 0; used <= 0; flight <= 0;
        end
    end
endmodule
