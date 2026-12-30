#!/bin/sh
# Can this user run Docker and open the board's serial port?
#   tools/permissions.sh               only checks; changes nothing
#   tools/permissions.sh --fix docker  add yourself to the `docker` group
#   tools/permissions.sh --fix serial  add yourself to the serial port's group
#                                      (only needed to chat without Docker)
# --fix uses sudo. Use another tool with e.g. SUDO=pkexec.
user=${SUDO_USER:-$(id -un)}
SUDO=${SUDO-sudo}
port=$(ls /dev/serial/by-id/usb-1209_* /dev/serial/by-id/usb-1d50_6130* 2>/dev/null | head -1)
serial=dialout                                   # Debian, Ubuntu, Fedora
getent group dialout >/dev/null || serial=uucp   # Arch
[ -n "$port" ] && serial=$(stat -L -c %G "$port")

listed() { id -nG "$user" | tr ' ' '\n' | grep -qx "$1"; }      # in the system's list
active() { [ "$(id -u)" = 0 ] || id -nG | tr ' ' '\n' | grep -qx "$1"; }  # in this session

if [ "${1:-}" = --fix ]; then
  case "${2:-}" in
    docker) group=docker; echo "Note: members of 'docker' can become root on this computer." ;;
    serial) group=$serial ;;
    *) echo "Usage: $0 --fix docker|serial"; exit 2 ;;
  esac
  if listed "$group"; then echo "$user is already in '$group'."
  else
    getent group "$group" >/dev/null || { echo "There is no '$group' group. Is it installed?"; exit 1; }
    echo "Running: $SUDO usermod -aG $group $user"
    $SUDO usermod -aG "$group" "$user" || exit 1
  fi
  echo "Now log out and back in (or restart) so that it takes effect."
  exit 0
fi

bad=0
if ! command -v docker >/dev/null; then
  echo "[missing] Docker. Ubuntu/Debian: sudo apt install docker.io"; bad=1
elif docker info >/dev/null 2>&1; then echo "[ok]      Docker works"
elif listed docker && ! active docker; then
  echo "[wait]    You are in the 'docker' group, but this session does not know it yet: log out and back in"; bad=1
elif ! listed docker && [ "$(id -u)" != 0 ]; then
  echo "[missing] You are not in the 'docker' group. Run: tools/permissions.sh --fix docker"; bad=1
else echo "[missing] Docker is not running. Run: sudo systemctl enable --now docker"; bad=1
fi

if active "$serial"; then echo "[ok]      Serial port group '$serial'"
elif listed "$serial"; then echo "[wait]    Serial port group '$serial': log out and back in (only matters without Docker)"
else echo "[note]    You are not in '$serial'. Fine with Docker. Without it, run: tools/permissions.sh --fix serial"
fi

if [ -n "$port" ]; then echo "[ok]      Board found: $(realpath "$port")"
else echo "[note]    Board not found: plug it in with a data cable, or press its button"
fi
exit $bad
