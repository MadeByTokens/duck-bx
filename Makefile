# TinyFPGA BX: everything runs in Docker. Usage: make <target> [PROJECT=blink]
PROJECT ?= blink
IMAGE   ?= tinyfpga-bx
# Serial port; the board reports either USB ID. Override with DEV=/dev/ttyACMx
DEV     ?= $(realpath $(firstword $(wildcard /dev/serial/by-id/usb-1209_2100* /dev/serial/by-id/usb-1d50_6130*)))

DIR  = projects/$(PROJECT)
RUN  = docker run --rm --network none -u $(shell id -u):$(shell id -g) -v "$(CURDIR)":/work
# Only these commands can see the board.
BOARD = $(RUN) --device $(DEV) --group-add $(shell stat -c %g $(DEV)) $(IMAGE)

.PHONY: setup install chat check web-check duck-sim duck-build help image build sim info backup prog probe clean check-dev
help:
	@echo "make setup                      check permissions, build the small helper image"
	@echo "make install                    safely program Duck BX (release/duck.*) into the board"
	@echo "make chat                       talk to Duck BX over USB serial (starts it if needed)"
	@echo "make check                      compare the real board with the reference (600/600)"
	@echo "make web-check                  verify the browser JS emulator (600/600 + 7 ASCII turns)"
	@echo "make probe                      read-only flash JEDEC ID and status register probe"
	@echo "make duck-sim | duck-build      run Verilator suites / rebuild release/duck.bin"
	@echo "make image | build | sim | info | backup | prog | clean  [PROJECT=$(PROJECT)]"

image:
	docker build -t $(IMAGE) -f docker/Dockerfile .

build sim:
	$(RUN) $(IMAGE) make -C $(DIR) -f ../project.mk $@

check-dev:
	@test -n "$(DEV)" || { echo "Bootloader not found: plug the board in, then press its button (or run ./duck.sh boot if Duck BX is running)"; exit 1; }

info: check-dev
	$(BOARD) python3 -m tinyprog --pyserial --meta

backup: check-dev
	@mkdir -p backups
	$(BOARD) python3 /opt/tools/flash_backup.py $(DEV) backups/flash-$(shell date +%Y%m%d-%H%M%S).bin

# Writes the user image area only; safe_flash enforces bounds and verifies readback.
prog: check-dev build
	$(BOARD) python3 tools/safe_flash.py --port $(DEV) --bitstream $(DIR)/build/top.bin

probe:
	@./duck.sh probe

clean:
	rm -rf $(DIR)/build

# ---- Duck BX
setup:
	@./duck.sh setup
install:
	@./duck.sh install
chat:
	@./duck.sh chat
check:
	@./duck.sh check

web-check:
	node web/verify_emulator.mjs

# The targets below need the big toolchain image (make image).
duck-sim:
	sim/duck_sim.sh

duck-build:
	$(RUN) $(IMAGE) sh fpga/duck_build.sh duck 0
	cp fpga/build/duck.bin release/duck.bin
