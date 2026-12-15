#!/usr/bin/env bash
# Usage: ./run_device.sh P M K N [extra compile/launch flags]
# Compiles with SdkCompiler and launches on WSE-3 via SdkLauncher (appliance python).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 P M K N [--kt-sub K] [--fp16-format bf16|f16] [--out-f32] [--warmup W] [--repeat R]" >&2
  exit 2
fi

P=$1; M=$2; K=$3; N=$4
shift 4
if [ $((M % P)) -ne 0 ] || [ $((K % P)) -ne 0 ] || [ $((N % P)) -ne 0 ]; then
  echo "M=$M, K=$K, N=$N must all be divisible by P=$P" >&2
  exit 2
fi
Mt=$((M / P)); Kt=$((K / P)); Nt=$((N / P))

compile_args=()
launch_args=()
out_dir=""
has_compile_out=0
need_arg() { [ "$#" -ge 2 ] || { echo "Missing value for $1" >&2; exit 2; }; }
while [ "$#" -gt 0 ]; do
  case "$1" in
    --fp16-format|--kt-sub)
      need_arg "$@"; compile_args+=("$1" "$2"); launch_args+=("$1" "$2"); shift 2 ;;
    --out-f32)
      compile_args+=("$1"); launch_args+=("$1"); shift ;;
    --fabric-dims|--channels)
      need_arg "$@"; compile_args+=("$1" "$2"); shift 2 ;;
    --output-dir)
      need_arg "$@"; out_dir="$2"; compile_args+=("$1" "$2"); shift 2 ;;
    --compile-out)
      need_arg "$@"; has_compile_out=1; launch_args+=("$1" "$2"); shift 2 ;;
    --warmup|--repeat|--input-mode|--seed)
      need_arg "$@"; launch_args+=("$1" "$2"); shift 2 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if [ -n "$out_dir" ] && [ "$has_compile_out" -eq 0 ]; then
  launch_args+=(--compile-out "$out_dir")
fi

echo "SUMMA device: P=$P M=$M K=$K N=$N (Mt=$Mt Kt=$Kt Nt=$Nt)"
python compile.py --mode device --P "$P" --Mt "$Mt" --Kt "$Kt" --Nt "$Nt" "${compile_args[@]}"
python launch_device.py --P "$P" --M "$M" --K "$K" --N "$N" "${launch_args[@]}"
