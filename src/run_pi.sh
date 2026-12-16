#!/usr/bin/env bash
# Run from the extracted v4 folder on the Raspberry Pi.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import numpy, spidev'
test -e /dev/spidev0.0 || { echo "SPI0 CE0 device missing"; exit 1; }
if [[ ${1:-} == --flash ]]; then
    shift
    chip=${CHIP:-/dev/gpiochip0}
    test -e "$chip" || { echo "Missing $chip"; exit 1; }
    sha256sum -c release/SHA256SUMS
    make programmer
    echo "Replacing IceZero boot flash with v4 using $chip"
    sudo ./build/icezprog "$chip" release/smallvta-v4.bin
    sleep 1
fi
python3 -u benchmark.py "$@"
