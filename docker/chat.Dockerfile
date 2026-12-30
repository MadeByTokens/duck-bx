# Everything needed to program Duck BX and verify it over USB serial. Nothing else.
# Built by ./duck.sh. The repository is mounted read-only at /work, so this image
# holds only Debian packages and does not go stale when the project changes.
FROM debian:trixie-slim

# python3-serial is all the chat needs; the rest is for programming (tinyprog).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-serial \
      python3-intelhex python3-tqdm python3-six python3-packaging \
      python3-usb python3-pkg-resources python3-jsonschema \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/work/third_party/tinyprog:/work/third_party/jsonmerge \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /work
