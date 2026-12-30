#!/bin/sh
# Build and run Duck BX Verilator bit-exact testbenches inside tinyfpga-bx container.
#   sim/duck_sim.sh        run both duck_brain and full-chip duck_term tests
#   sim/duck_sim.sh brain  run only duck_brain
#   sim/duck_sim.sh term   run only full-chip duck_term
set -e
cd "$(dirname "$0")/.."
MODE=${1:-all}
docker run --rm --network none -u "$(id -u):$(id -g)" -v "$PWD":/work tinyfpga-bx sh -c "
  set -e
  if [ '$MODE' = all ] || [ '$MODE' = brain ]; then
    echo '=== duck_brain Verilator ==='
    verilator --cc --exe --build -O3 -j 4 -Wno-WIDTH -Wno-fatal --Mdir sim/build/duck_brain --top-module duck_brain_top \
      sim/duck_brain_top.v rtl/duck_brain.v rtl/duck_flash_reader.v rtl/mulshift.v sim/duck_brain_tb.cpp \
      >sim/build/duck_brain.log 2>&1 || { grep -E '%Error|error:' -A3 sim/build/duck_brain.log | head -40; exit 1; }
    sim/build/duck_brain/Vduck_brain_top
  fi
  if [ '$MODE' = all ] || [ '$MODE' = term ]; then
    echo '=== duck_term (full-chip) Verilator ==='
    verilator --cc --exe --build -O3 -j 4 -Wno-WIDTH -Wno-fatal --Mdir sim/build/duck_term --top-module duck_term_top \
      sim/duck_term_top.v rtl/duck_terminal.v rtl/duck_brain.v rtl/duck_flash_reader.v rtl/duck_mood_led.v rtl/mulshift.v sim/duck_term_tb.cpp \
      >sim/build/duck_term.log 2>&1 || { grep -E '%Error|error:' -A3 sim/build/duck_term.log | head -40; exit 1; }
    sim/build/duck_term/Vduck_term_top
  fi
"
