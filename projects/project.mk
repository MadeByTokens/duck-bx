# Shared rules, run inside the container from projects/<name>/
.PHONY: build sim
build: build/top.bin
sim: build/top_tb.vvp
	verilator --lint-only --top-module top top.v
	vvp -N $<

build/top.json: top.v
	@mkdir -p build
	yosys -q -l build/yosys.log -p 'synth_ice40 -top top -json $@' $<

# Fails if the design cannot run at the board's 16 MHz clock.
build/top.asc: build/top.json pins.pcf
	nextpnr-ice40 -q -l build/nextpnr.log --lp8k --package cm81 --freq 16 \
	  --json $< --pcf pins.pcf --asc $@

build/top.bin: build/top.asc
	icetime -d lp8k -c 16 -mtr build/timing.rpt $<
	icepack $< $@

build/top_tb.vvp: top.v top_tb.v
	@mkdir -p build
	iverilog -g2012 -Wall -s top_tb -o $@ $^

.DELETE_ON_ERROR:
