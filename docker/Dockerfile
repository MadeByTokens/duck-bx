FROM debian:trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      make yosys nextpnr-ice40 fpga-icestorm fpga-icestorm-chipdb iverilog verilator \
      python3 python3-serial python3-intelhex python3-tqdm python3-six \
      python3-packaging python3-usb python3-pkg-resources python3-jsonschema \
 && rm -rf /var/lib/apt/lists/*

# Inspectable copies from this repo (see third_party/README.md), not PyPI.
COPY third_party/tinyprog/tinyprog /opt/vendor/tinyprog
COPY third_party/jsonmerge/jsonmerge /opt/vendor/jsonmerge
COPY tools/flash_backup.py /opt/tools/flash_backup.py

# -P (PYTHONSAFEPATH): never import modules from the mounted work directory.
ENV PYTHONPATH=/opt/vendor PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
WORKDIR /work
