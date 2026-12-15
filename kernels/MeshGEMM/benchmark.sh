#!/usr/bin/env bash
# Standard device config: 8B-4K-256 scale (P=256 -> 65,536 PEs, M=K=N=4096, bf16 -> f32 acc).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p log
./run_device.sh 256 4096 4096 4096 "$@" | tee log/device_4k_256.log
