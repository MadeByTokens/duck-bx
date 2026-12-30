// look in pins.pcf for all the pin names on the TinyFPGA BX board
module top (
    input CLK,    // 16MHz clock
    output LED,   // User/boot LED next to power LED
    output USBPU  // USB pull-up resistor
);
    // drive USB pull-up resistor to '0' to disable USB
    assign USBPU = 0;

    // 8 hard flashes in about 1 second, then about 1 second dark.
    // Chosen to look nothing like the bootloader's slow fade in and out.
    reg [24:0] blink_counter = 0;

    always @(posedge CLK) begin
        blink_counter <= blink_counter + 1;
    end

    // bit 24: flashing half / dark half; bit 20: on/off, 65 ms each
    assign LED = !blink_counter[24] && blink_counter[20];
endmodule
