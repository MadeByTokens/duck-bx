#!/usr/bin/env python3
"""Safe TinyFPGA BX flasher and read-only flash probe.

This is the ONLY tool used to write to the TinyFPGA BX during development and
release. It enforces hard, non-interactive safety checks so the bootloader
(0x00000-0x28000) and SPI status registers cannot be modified by accident:

  - No --addr flag (addresses always come from verified board metadata)
  - No --update-bootloader or --security flags
  - No SPI status-register write commands (0x01 / 0x31)
  - Hard-aborts on any bounds, sync-word, or metadata mismatch (never prompts)
  - Sector-by-sector readback verification before booting the FPGA

Examples:
  python3 tools/safe_flash.py --dry-run --bitstream release/duck.bin --userdata release/duck_weights.bin
  python3 tools/safe_flash.py --port /dev/ttyACM0 --probe
  python3 tools/safe_flash.py --port /dev/ttyACM0 --userdata release/duck_weights.bin --bitstream release/duck.bin
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FLASH_SIZE = 0x100000
BOOTLOADER_END = 0x28000
USERIMAGE_RANGE = (0x28000, 0x50000)   # 163,840 bytes (160 KiB)
USERDATA_RANGE = (0x50000, 0x100000)   # 720,896 bytes (704 KiB)
SECTOR_SIZE = 4096
MIN_BITSTREAM_BYTES = 1024
ICE40_SYNC = b"\x7e\xaa\x99\x7e"


def _erased_span(length):
    return ((length + SECTOR_SIZE - 1) // SECTOR_SIZE) * SECTOR_SIZE


def validate_addrmap(boot_range, img_range, data_range):
    """Ensure live board metadata matches the safe TinyFPGA BX flash layout."""
    if boot_range is None or img_range is None or data_range is None:
        raise ValueError(
            f"Incomplete board address map: boot={boot_range}, "
            f"userimage={img_range}, userdata={data_range}"
        )
    if boot_range[1] > img_range[0]:
        raise ValueError(
            f"Bootloader end 0x{boot_range[1]:06x} overlaps userimage start 0x{img_range[0]:06x}"
        )
    if img_range != USERIMAGE_RANGE:
        raise ValueError(
            f"Unexpected userimage range 0x{img_range[0]:06x}-0x{img_range[1]:06x} "
            f"(expected 0x{USERIMAGE_RANGE[0]:06x}-0x{USERIMAGE_RANGE[1]:06x})"
        )
    if data_range != USERDATA_RANGE:
        raise ValueError(
            f"Unexpected userdata range 0x{data_range[0]:06x}-0x{data_range[1]:06x} "
            f"(expected 0x{USERDATA_RANGE[0]:06x}-0x{USERDATA_RANGE[1]:06x})"
        )


def validate_bitstream(path, img_range=USERIMAGE_RANGE):
    """Validate an iCE40 bitstream file and return its raw bytes."""
    start, end = img_range
    if start < BOOTLOADER_END or start % SECTOR_SIZE != 0 or end > FLASH_SIZE or start >= end:
        raise ValueError(f"Unsafe userimage range: 0x{start:06x}-0x{end:06x}")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < MIN_BITSTREAM_BYTES:
        raise ValueError(
            f"Bitstream '{path}' is too small ({len(data)} bytes; minimum {MIN_BITSTREAM_BYTES})"
        )
    if ICE40_SYNC not in data[:512]:
        raise ValueError(
            f"Bitstream '{path}' is missing the iCE40 sync word ({ICE40_SYNC.hex().upper()}) "
            "in the first 512 bytes"
        )
    erased = _erased_span(len(data))
    if start + len(data) > end or start + erased > end:
        raise ValueError(
            f"Bitstream '{path}' ({len(data)} bytes, erase span {erased} bytes) does not fit in "
            f"userimage area 0x{start:06x}-0x{end:06x} ({end - start} bytes)"
        )
    return data


def validate_userdata(path, data_range=USERDATA_RANGE):
    """Validate a user-data / weights binary and return its raw bytes."""
    start, end = data_range
    if start < USERIMAGE_RANGE[1] or start % SECTOR_SIZE != 0 or end > FLASH_SIZE or start >= end:
        raise ValueError(f"Unsafe userdata range: 0x{start:06x}-0x{end:06x}")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) == 0:
        raise ValueError(f"Userdata '{path}' is empty")
    erased = _erased_span(len(data))
    if start + len(data) >= end or start + erased > end:
        raise ValueError(
            f"Userdata '{path}' ({len(data)} bytes, erase span {erased} bytes) does not fit "
            f"strictly inside userdata area 0x{start:06x}-0x{end:06x} ({end - start} bytes)"
        )
    return data


def import_tinyprog():
    """Import vendored tinyprog (and jsonmerge) without requiring a global install."""
    try:
        from tinyprog import SerialPort, TinyProg
    except ImportError:
        for rel in ("third_party/tinyprog", "third_party/jsonmerge"):
            p = os.path.join(ROOT, rel)
            if p not in sys.path:
                sys.path.insert(0, p)
        from tinyprog import SerialPort, TinyProg
    return SerialPort, TinyProg


def decode_flash_info(jedec_bytes, sr1_byte, sr2_byte):
    """Decode JEDEC ID and status registers (read-only) for common TinyFPGA BX flashes."""
    if len(jedec_bytes) < 3:
        return f"Short JEDEC ID response: {bytes(jedec_bytes).hex()}"
    mfr, dev_type, cap = jedec_bytes[0], jedec_bytes[1], jedec_bytes[2]
    sr1 = sr1_byte[0] if sr1_byte else None
    sr2 = sr2_byte[0] if sr2_byte else None
    sr1_s = f"0x{sr1:02x}" if sr1 is not None else "n/a"
    sr2_s = f"0x{sr2:02x}" if sr2 is not None else "n/a"

    lines = [
        f"JEDEC ID: {mfr:02x} {dev_type:02x} {cap:02x}",
        f"Status registers: SR1={sr1_s}, SR2={sr2_s}",
    ]
    if (mfr, dev_type) == (0x1F, 0x85):
        qe = bool(sr2 & 0x02) if sr2 is not None else None
        bp = (sr1 >> 2) & 0x0F if sr1 is not None else None
        lines.append(f"Detected: Adesto AT25SF081 (QE [SR2.1] = {qe}, BP [SR1.5:2] = {bp})")
    elif (mfr, dev_type) == (0x9D, 0x60):
        qe = bool(sr1 & 0x40) if sr1 is not None else None
        bp = (sr1 >> 2) & 0x0F if sr1 is not None else None
        lines.append(f"Detected: ISSI IS25LP080D (QE [SR1.6] = {qe}, BP [SR1.5:2] = {bp})")
    elif (mfr, dev_type) == (0xEF, 0x40):
        qe = bool(sr2 & 0x02) if sr2 is not None else None
        bp = (sr1 >> 2) & 0x07 if sr1 is not None else None
        lines.append(f"Detected: Winbond W25Q80 (QE [SR2.1] = {qe}, BP [SR1.4:2] = {bp})")
    else:
        lines.append(f"Unknown flash vendor/part: 0x{mfr:02x} 0x{dev_type:02x} 0x{cap:02x}")
    return "\n".join(lines)


def _read_addrmap(fpga):
    return (
        fpga.meta.bootloader_addr_range(),
        fpga.meta.userimage_addr_range(),
        fpga.meta.userdata_addr_range(),
    )


def _print_ranges(boot_range, img_range, data_range):
    print(f"bootloader: 0x{boot_range[0]:06x}-0x{boot_range[1]:06x} (read-only, never written)")
    print(f"userimage:  0x{img_range[0]:06x}-0x{img_range[1]:06x}")
    print(f"userdata:   0x{data_range[0]:06x}-0x{data_range[1]:06x}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--port", help="serial device for TinyFPGA BX bootloader (e.g. /dev/ttyACM0)")
    p.add_argument("--bitstream", help="iCE40 bitstream (.bin) for userimage area 0x28000-0x50000")
    p.add_argument("--userdata", help="weights/data (.bin) for userdata area 0x50000-0x100000")
    p.add_argument("--probe", action="store_true", help="read-only board metadata, JEDEC ID, and SR1/SR2 probe")
    p.add_argument("--dry-run", action="store_true", help="validate files (and board metadata if --port is set) without writing")
    p.add_argument("--no-boot", action="store_true", help="remain in bootloader after programming")
    a = p.parse_args(argv)

    if not (a.bitstream or a.userdata or a.probe):
        p.error("specify at least one of --bitstream, --userdata, or --probe")

    try:
        bs = validate_bitstream(a.bitstream) if a.bitstream else None
        ud = validate_userdata(a.userdata) if a.userdata else None
    except (OSError, ValueError) as e:
        sys.exit(f"ERROR: {e}")

    if bs is not None:
        print(
            f"[ok] bitstream '{a.bitstream}': {len(bs)} bytes "
            f"(0x{USERIMAGE_RANGE[0]:06x}-0x{USERIMAGE_RANGE[0] + len(bs):06x}, "
            f"erase span {_erased_span(len(bs))} bytes)"
        )
    if ud is not None:
        print(
            f"[ok] userdata  '{a.userdata}': {len(ud)} bytes "
            f"(0x{USERDATA_RANGE[0]:06x}-0x{USERDATA_RANGE[0] + len(ud):06x}, "
            f"erase span {_erased_span(len(ud))} bytes)"
        )

    if a.dry_run and not a.port and not a.probe:
        print("[ok] dry-run validation passed (no device opened)")
        return 0

    if not a.port:
        p.error("--port is required unless using --dry-run without --probe")

    SerialPort, TinyProg = import_tinyprog()

    def progress(msg):
        if isinstance(msg, str):
            print(f"    {msg}")

    port_obj = SerialPort(a.port)
    with port_obj:
        fpga = TinyProg(port_obj, progress=progress)
        if not fpga.is_bootloader_active():
            sys.exit("ERROR: Bootloader not active. Press the board's reset button and retry.")

        try:
            boot_range, img_range, data_range = _read_addrmap(fpga)
            validate_addrmap(boot_range, img_range, data_range)
            if a.bitstream:
                bs = validate_bitstream(a.bitstream, img_range)
            if a.userdata:
                ud = validate_userdata(a.userdata, data_range)
        except Exception as e:
            sys.exit(f"ERROR: Board metadata safety check failed: {e}")

        print("[ok] live board metadata verified:")
        _print_ranges(boot_range, img_range, data_range)

        if a.probe:
            board_meta = (fpga.meta.root or {}).get("boardmeta", {})
            print(f"board: {board_meta.get('name', 'unknown')} (uuid={board_meta.get('uuid', 'unknown')})")
            jedec = fpga.read_id()
            sr1 = fpga.cmd(0x05, read_len=1)
            sr2 = fpga.cmd(0x35, read_len=1)
            print(decode_flash_info(jedec, sr1, sr2))
            return 0

        if a.dry_run:
            print("[ok] dry-run passed against live board (no flash erase or write performed)")
            return 0

        if ud is not None:
            print(f"Programming userdata at 0x{data_range[0]:06x} ({len(ud)} bytes)...")
            if not fpga.program_bitstream(data_range[0], ud):
                sys.exit("ERROR: Userdata programming/verification failed. Not booting FPGA.")

        if bs is not None:
            print(f"Programming bitstream at 0x{img_range[0]:06x} ({len(bs)} bytes)...")
            if not fpga.program_bitstream(img_range[0], bs):
                sys.exit("ERROR: Bitstream programming/verification failed. Not booting FPGA.")

        if not a.no_boot:
            print("Booting user design...")
            fpga.boot()
        else:
            print("Staying in bootloader (--no-boot).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
