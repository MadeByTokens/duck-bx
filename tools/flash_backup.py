"""Read the whole TinyFPGA BX SPI flash to a file. Never writes to the flash."""
import argparse
import hashlib
import os
import sys

from tinyprog import SerialPort, TinyProg

FLASH_SIZE = 1024 * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("output")
    args = parser.parse_args()

    if os.path.exists(args.output):
        sys.exit(f"{args.output} already exists, not overwriting it")

    port = SerialPort(args.port)
    with port:  # __enter__ returns None, so "as port" would not work
        fpga = TinyProg(port)
        if not fpga.is_bootloader_active():
            sys.exit("Bootloader not active: press the reset button")
        # Two passes, because the protocol has no checksum.
        first = fpga.read(0, FLASH_SIZE, disable_progress=False, max_length=4096)
        second = fpga.read(0, FLASH_SIZE, disable_progress=False, max_length=4096)

    if len(first) != FLASH_SIZE:
        sys.exit(f"Short read: {len(first)} of {FLASH_SIZE} bytes")
    if first != second:
        sys.exit("The two reads differ, backup not saved")

    with open(args.output, "xb") as f:
        f.write(first)
    print(f"{args.output}: {len(first)} bytes, two identical reads")
    print(f"sha256 {hashlib.sha256(first).hexdigest()}")


if __name__ == "__main__":
    main()
