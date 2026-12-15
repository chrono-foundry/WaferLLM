#!/usr/bin/env bash
# Standard device config: P=256 (65,536 PEs), M=N=4096, bf16 -> f32 acc.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p log
./run_device.sh 256 4096 4096 "$@" | tee log/device_4k_256.log
