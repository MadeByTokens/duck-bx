#!/bin/sh
# Inside tinyfpga-bx container: fpga/duck_build.sh [name] [SELF_RETURN]
# Writes fpga/build/<name>.bin. Runs 8 parallel free-HeAP placements (set FLOORPLAN=1
# to also constrain seeds 1-4 to fpga/duck_floorplan.py) and keeps best clk48.
set -e
n=${1:-duck}; SR=${2:-0}; B=fpga/build; mkdir -p "$B"
SRC="fpga/duck_top.v rtl/duck_brain.v rtl/duck_flash_reader.v rtl/duck_terminal.v rtl/duck_mood_led.v rtl/mulshift.v third_party/usb_cdc/*.v"
yosys -q -l "$B/$n.yosys.log" -p "read_verilog -sv $SRC; chparam -set SELF_RETURN $SR duck_top; synth_ice40 -device lp -abc9 -dffe_min_ce_use 4 -top duck_top -json $B/$n.json" >"$B/$n.warn" 2>&1 || { tail -20 "$B/$n.warn"; exit 1; }

SEEDS="${SEEDS:-1 2 3 4 5 6 7 8}"
for s in $SEEDS; do
  EXTRA=""
  if [ "${FLOORPLAN:-0}" = 1 ] && [ "$s" -le 4 ] 2>/dev/null; then
    EXTRA="--pre-place fpga/duck_floorplan.py"
  fi
  nextpnr-ice40 -q -l "$B/$n.$s.log" --lp8k --package cm81 \
    --pre-pack fpga/duck_clocks.py $EXTRA \
    --opt-timing \
    --json "$B/$n.json" --pcf projects/blink/pins.pcf \
    --asc "$B/$n.$s.asc" --seed "$s" --timing-allow-fail >/dev/null 2>&1 &
done
wait

# USB: nextpnr cannot model usb_cdc's clk_gate_q (every 4th clock = 12 MHz = 83.3 ns),
# so worst-case clk48 reports ~38-42 MHz even with >3x margin on real multi-cycle paths.
# Default MIN_USB=36 (>3.0x margin on real 12 MHz clk_gate_q paths at ~88% LC density);
# always picks the highest clk48 seed with 32/32 RAM and CLK PASS.
MIN_USB=${MIN_USB:-36}
best=0; pick=""; rm -f "$B/$n.bin"
for s in $SEEDS; do
  tag="free"
  if [ "${FLOORPLAN:-0}" = 1 ] && [ "$s" -le 4 ] 2>/dev/null; then tag="flrp"; fi
  usb=$(grep "Max frequency" "$B/$n.$s.log" | tail -2 | grep clk48 | grep -oE '[0-9]+\.[0-9]+' | head -1)
  brain=$(grep "Max frequency" "$B/$n.$s.log" | tail -2 | grep -v clk48 | grep -oE '[0-9]+\.[0-9]+ MHz \([A-Z]+' | head -1)
  ram=$(grep "ICESTORM_RAM:" "$B/$n.$s.log" | tail -1 | grep -oE '[0-9]+/ *[0-9]+' | tr -d ' ')
  lc=$(grep "ICESTORM_LC:" "$B/$n.$s.log" | tail -1 | grep -oE '[0-9]+/ *[0-9]+' | tr -d ' ')
  echo "placement $s ($tag): USB ${usb:-?} MHz, brain ${brain:-?}), LC ${lc:-?}, RAM ${ram:-?}"
  [ -n "$usb" ] && [ -n "$brain" ] || continue
  [ "$ram" = "32/32" ] || continue
  case "$brain" in *PASS) ;; *) continue ;; esac
  if [ "$(echo "$usb $MIN_USB $best" | awk '{print ($1 >= $2 && $1 > $3)}')" = 1 ]; then
    best=$usb; pick=$s
  fi
done
[ -n "$pick" ] || { echo "no placement meets timing (32/32 RAM, CLK>=16 MHz, clk48>=$MIN_USB MHz)"; exit 1; }
grep -E "ICESTORM_(LC|RAM)|SB_GB:" "$B/$n.$pick.log" | tail -3
icepack "$B/$n.$pick.asc" "$B/$n.bin"
echo "kept placement $pick (USB $best MHz)"
