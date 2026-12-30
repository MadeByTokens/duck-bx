#!/bin/sh
# Duck BX on the TinyFPGA BX. Needs only a serial terminal to chat; Linux + Docker
# are used below for flashing, probing, and bit-exact verification.
#   ./duck.sh                wake from bootloader if needed and open screen
#   ./duck.sh chat           same as default
#   ./duck.sh setup          check permissions and build the small Docker helper image
#   ./duck.sh install        safely program released Duck BX (release/duck.*) into the board
#   ./duck.sh flash ...      safely program a dev bitstream/userdata via tools/safe_flash.py
#   ./duck.sh probe          read-only flash metadata, JEDEC ID, and status register probe
#   ./duck.sh check          verify 600/600 binary tokens & loops + raw ASCII chat on silicon
#   ./duck.sh boot           return running board to bootloader (1209:2100) for reflashing
set -e
cd "$(dirname "$0")"
FILE=docker/chat.Dockerfile
IMAGE=duck-bx-tools:$(cksum <"$FILE" | cut -d' ' -f1)   # a changed Dockerfile gets a new image

need_image() {
  docker info >/dev/null 2>&1 || { tools/permissions.sh || true; exit 1; }
  docker image inspect "$IMAGE" >/dev/null 2>&1 && return
  echo "Building the Docker helper image (once)..."
  docker build -q -t "$IMAGE" - <"$FILE" >/dev/null
}

running() { ls /dev/serial/by-id/usb-1209_0001* 2>/dev/null | head -1; }
loader()  { ls /dev/serial/by-id/usb-1209_2100* /dev/serial/by-id/usb-1d50_6130* 2>/dev/null | head -1; }

wait_for() {
  n=0
  while [ -z "$($1)" ]; do
    n=$((n + 1)); [ "$n" -gt 50 ] && return 1
    sleep 0.2
  done
  sleep 0.5   # let udev finish setting port permissions
}

on_board() {
  port=$(realpath "$1"); shift
  tty=-i; [ -t 0 ] && [ -t 1 ] && tty=-it
  docker run --rm $tty --network none -u "$(id -u):$(id -g)" --device "$port" \
    --group-add "$(stat -c %g "$port")" -e PORT="$port" -v "$PWD":/work:ro "$IMAGE" "$@"
}

missing() { echo "Board not found. Plug it in with a data cable, or press its reset button."; exit 1; }

wake() {
  [ -n "$(running)" ] && return
  lp=$(loader)
  [ -n "$lp" ] || { echo "Duck BX not found. Plug it in with a data cable."; exit 1; }
  printf '\0' > "$lp"
  n=0
  while [ -z "$(running)" ]; do
    n=$((n + 1))
    [ "$n" -gt 25 ] && { echo "Board did not enumerate as Duck BX (1209:0001)."; exit 1; }
    sleep 0.2
  done
  sleep 0.3
}

to_loader() {
  [ -n "$(loader)" ] && return
  [ -n "$(running)" ] || missing
  on_board "$(running)" sh -c 'python3 host/duck_check.py --bootloader --port "$PORT"' </dev/null
  wait_for loader || missing
}

case "${1:-chat}" in
  chat)
    wake
    port=$(running)
    echo "Quit screen: Ctrl+A, then k, then y"
    exec screen "$port" 115200
    ;;
  setup)
    tools/permissions.sh
    need_image
    echo "Ready. Next: ./duck.sh install"
    ;;
  install)
    need_image
    to_loader
    port=$(realpath "$(loader)")
    on_board "$port" python3 tools/safe_flash.py --port "$port" \
      --userdata release/duck_weights.bin --bitstream release/duck.bin </dev/null
    wait_for running || { echo "Programmed, but Duck BX did not start."; exit 1; }
    echo "Duck BX is ready. Next: ./duck.sh"
    ;;
  flash)
    shift
    need_image
    to_loader
    port=$(realpath "$(loader)")
    on_board "$port" python3 tools/safe_flash.py --port "$port" "$@" </dev/null
    ;;
  probe)
    need_image
    to_loader
    port=$(realpath "$(loader)")
    on_board "$port" python3 tools/safe_flash.py --port "$port" --probe </dev/null
    ;;
  check)
    need_image
    wake
    port=$(realpath "$(running)")
    on_board "$port" python3 host/duck_check.py --port "$port" </dev/null
    ;;
  boot|bootloader)
    need_image
    to_loader
    echo "The board is in its bootloader."
    ;;
  *)
    sed -n '2,11s/^# \{0,1\}//p' "$0"
    exit 2
    ;;
esac
