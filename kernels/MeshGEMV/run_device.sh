#!/usr/bin/env bash
# Usage: ./run_device.sh P M N [extra compile/launch flags]
# Compiles with SdkCompiler and launches on WSE-3 via SdkLauncher (appliance python).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 P M N [--fp16-format bf16|f16] [--out-f32] [--warmup W] [--repeat R]" >&2
  exit 2
fi

need_arg() {
  [ "$#" -ge 2 ] || { echo "Missing value for $1" >&2; exit 2; }
}

P=$1; M=$2; N=$3
shift 3
if [ "$P" -le 0 ]; then
  echo "P=$P must be positive" >&2
  exit 2
fi
if [ $((M % P)) -ne 0 ] || [ $((N % P)) -ne 0 ]; then
  echo "M=$M and N=$N must both be divisible by P=$P" >&2
  exit 2
fi

compile_args=()
launch_args=()
output_dir=""
has_compile_out=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --fp16-format)
      need_arg "$@"
      compile_args+=("$1" "$2"); launch_args+=("$1" "$2"); shift 2 ;;
    --out-f32)
      compile_args+=("$1"); launch_args+=("$1"); shift ;;
    --output-dir)
      need_arg "$@"
      output_dir=$2
      compile_args+=("$1" "$2"); shift 2 ;;
    --fabric-dims|--channels)
      need_arg "$@"
      compile_args+=("$1" "$2"); shift 2 ;;
    --compile-out)
      need_arg "$@"
      has_compile_out=1
      launch_args+=("$1" "$2"); shift 2 ;;
    --warmup|--repeat|--input-mode|--seed)
      need_arg "$@"
      launch_args+=("$1" "$2"); shift 2 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$output_dir" ] && [ "$has_compile_out" -eq 0 ]; then
  launch_args+=(--compile-out "$output_dir")
fi

echo "MeshGEMV device: P=$P M=$M N=$N"
python compile.py --mode device --P "$P" --M "$M" --N "$N" "${compile_args[@]}"
python launch_device.py --P "$P" --M "$M" --N "$N" "${launch_args[@]}"
