// Checks the LED against the expected pattern for all 32 steps.
// Each step lasts 2^20 clocks, so jump to just before each step boundary
// instead of simulating all 34 million clocks.
`timescale 1ns / 1ps
module top_tb;
    reg CLK = 0;
    wire LED, USBPU;
    integer step, errors = 0;
    reg [31:0] expected;

    top dut (.CLK(CLK), .LED(LED), .USBPU(USBPU));

    always #31.25 CLK = ~CLK; // 16 MHz

    task check(input integer s);
        if (LED !== expected[s % 32]) begin
            $display("FAIL step %0d: LED=%b expected=%b", s % 32, LED, expected[s % 32]);
            errors = errors + 1;
        end
    endtask

    initial begin
        $dumpfile("build/top_tb.vcd");
        $dumpvars(0, top_tb);
        // 8 flashes, then dark; first step shown is bit 0
        expected = 32'b00000000000000001010101010101010;
        for (step = 0; step < 32; step = step + 1) begin
            @(negedge CLK) dut.blink_counter = {step[4:0], 20'hFFFFE};
            @(negedge CLK) check(step);     // last clock of this step
            @(negedge CLK) check(step + 1); // first clock of the next
        end
        if (USBPU !== 1'b0) begin
            $display("FAIL: USBPU=%b expected 0", USBPU);
            errors = errors + 1;
        end
        if (errors != 0) $fatal(1, "%0d errors", errors);
        $display("PASS: 32 steps checked");
        $finish;
    end
endmodule
