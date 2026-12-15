#!/usr/bin/env python3
"""SUMMA WSE-3 device launcher via SdkLauncher (stdlib only)."""
import argparse
import json
import os
import shlex
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require_divisible(name, total, divisor):
    if total <= 0:
        raise ValueError(f"{name} must be positive, got {total}")
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    if total % divisor != 0:
        raise ValueError(f"{name}={total} must be divisible by {divisor}")


def cfg_name(P, Mt, Kt, Nt, fp16_format, out_f32, kt_sub):
    return (
        f"{P}_{Mt}_{Kt}_{Nt}_{fp16_format}"
        + ("_f32out" if out_f32 else "")
        + (f"_ks{kt_sub}" if kt_sub != Kt else "")
    )


def parse_args():
    ap = argparse.ArgumentParser(description="Launch SUMMA on WSE-3 via SdkLauncher")
    ap.add_argument("--P", required=True, type=int)
    ap.add_argument("--M", required=True, type=int)
    ap.add_argument("--K", required=True, type=int)
    ap.add_argument("--N", required=True, type=int)
    ap.add_argument("--kt-sub", type=int, default=0,
                    help="Micro-panel K split dividing Kt (0 = Kt)")
    ap.add_argument("--fp16-format", choices=["bf16", "f16"], default="bf16")
    ap.add_argument("--out-f32", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--input-mode", choices=["centered", "positive", "dyadic"], default="centered")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--compile-out", default=None, help="Directory holding artifact_<cfg>.json")
    return ap.parse_args()


def main():
    args = parse_args()
    require_divisible("M", args.M, args.P)
    require_divisible("K", args.K, args.P)
    require_divisible("N", args.N, args.P)
    Mt, Kt, Nt = args.M // args.P, args.K // args.P, args.N // args.P
    if args.kt_sub < 0:
        raise ValueError(f"--kt-sub must be >= 0, got {args.kt_sub}")
    kt_sub = Kt if args.kt_sub == 0 else args.kt_sub
    require_divisible("Kt", Kt, kt_sub)
    if not (0 <= args.warmup <= 32767) or not (1 <= args.repeat <= 32767):
        raise ValueError(
            f"Require 0 <= warmup <= 32767 and 1 <= repeat <= 32767, "
            f"got ({args.warmup}, {args.repeat})"
        )

    cfg = cfg_name(args.P, Mt, Kt, Nt, args.fp16_format, args.out_f32, kt_sub)
    out_dir = Path(args.compile_out or os.environ.get("CSL_BUILD_DIR") or (HERE / "compile_out")).resolve()
    artifact_file = out_dir / f"artifact_{cfg}.json"
    with open(artifact_file, "r", encoding="utf-8") as f:
        artifact_id = json.load(f)["artifact_id"]

    worker_args = [
        "--P", args.P, "--M", args.M, "--K", args.K, "--N", args.N,
        "--fp16-format", args.fp16_format,
        "--warmup", args.warmup,
        "--repeat", args.repeat,
        "--input-mode", args.input_mode,
        "--seed", args.seed,
    ]
    if args.kt_sub != 0:
        worker_args.extend(["--kt-sub", args.kt_sub])
    if args.out_f32:
        worker_args.append("--out-f32")

    quoted = " ".join(shlex.quote(str(a)) for a in worker_args)
    cmd = f"cs_python launch.py --name out --cmaddr %CMADDR% {quoted}".strip()

    from cerebras.sdk.client import SdkLauncher  # pylint: disable=import-error,import-outside-toplevel
    print(f"Start running [{cfg}]: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    with SdkLauncher(artifact_id, simulator=False, disable_version_check=True) as launcher:
        for path in (HERE / "launch.py", HERE / "host_common.py"):
            launcher.stage(str(path))
        print(launcher.run(cmd), flush=True)
    print(f"End running [{cfg}]: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
