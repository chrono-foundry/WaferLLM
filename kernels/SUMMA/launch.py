#!/usr/bin/env cs_python
"""Unified SUMMA host runtime driver (simulator and WSE-3 appliance worker)."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
    MemcpyDataType, MemcpyOrder, SdkRuntime,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import host_common as hc  # noqa: E402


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
    ap = argparse.ArgumentParser(description="Run compiled SUMMA on simulator or WSE-3")
    ap.add_argument("--P", required=True, type=int, help="PE grid side length (P >= 1)")
    ap.add_argument("--M", required=True, type=int, help="Rows of X")
    ap.add_argument("--K", required=True, type=int, help="Inner dimension")
    ap.add_argument("--N", required=True, type=int, help="Columns of W")
    ap.add_argument("--kt-sub", type=int, default=0,
                    help="Micro-panel K split dividing Kt (0 = Kt)")
    ap.add_argument("--fp16-format", choices=["bf16", "f16"], default="bf16")
    ap.add_argument("--out-f32", action="store_true")
    ap.add_argument("--warmup", type=int, default=None, help="Warmup iterations (default: 1 sim / 10 device)")
    ap.add_argument("--repeat", type=int, default=None, help="Timed iterations (default: 5 sim / 100 device)")
    ap.add_argument("--input-mode", choices=["centered", "positive", "dyadic"], default="centered")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--name", default=None, help="Artifact directory name (default: out_<cfg>)")
    ap.add_argument("--cmaddr", default=None, help="Appliance address on WSE-3; unset for simulator")
    ap.add_argument("--runtime-dir", default=None, help="Simulator runtime working directory")
    return ap.parse_args()


def main():
    args = parse_args()
    P, M, K, N = args.P, args.M, args.K, args.N
    require_divisible("M", M, P)
    require_divisible("K", K, P)
    require_divisible("N", N, P)
    Mt, Kt, Nt = M // P, K // P, N // P
    if args.kt_sub < 0:
        raise ValueError(f"--kt-sub must be >= 0, got {args.kt_sub}")
    kt_sub = Kt if args.kt_sub == 0 else args.kt_sub
    require_divisible("Kt", Kt, kt_sub)

    is_device = args.cmaddr is not None
    warmup = args.warmup if args.warmup is not None else (10 if is_device else 1)
    repeat = args.repeat if args.repeat is not None else (100 if is_device else 5)
    if not (0 <= warmup <= 32767) or not (1 <= repeat <= 32767):
        raise ValueError(f"Require 0 <= warmup <= 32767 and 1 <= repeat <= 32767, got ({warmup}, {repeat})")

    cfg = cfg_name(P, Mt, Kt, Nt, args.fp16_format, args.out_f32, kt_sub)
    art_name = args.name or f"out_{cfg}"
    art_path, chdir_target = hc.resolve_runtime_paths(HERE, art_name, args.cmaddr, args.runtime_dir)

    x_u16, w_u16, x_f32, w_f32 = hc.make_inputs(
        M, K, N, args.fp16_format, input_mode=args.input_mode, seed=args.seed,
    )
    x_h2d = hc.pack_h2d_16bit(hc.tile_X(x_u16, P, Mt, Kt))
    w_h2d = hc.pack_h2d_16bit(hc.tile_W(w_u16, P, Kt, Nt))

    if chdir_target is not None:
        os.chdir(chdir_target)

    runner = SdkRuntime(art_path, cmaddr=args.cmaddr) if is_device else SdkRuntime(art_path)
    runner.load()
    try:
        runner.run()
        sym_X = runner.get_id("X")
        sym_W = runner.get_id("W")
        sym_res = runner.get_id("res")
        sym_time = runner.get_id("time_memcpy")

        runner.memcpy_h2d(sym_X, x_h2d, 0, 0, P, P, Mt * Kt, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_16BIT,
                          order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        runner.memcpy_h2d(sym_W, w_h2d, 0, 0, P, P, Kt * Nt, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_16BIT,
                          order=MemcpyOrder.ROW_MAJOR, nonblock=False)

        runner.launch("init_task", nonblock=False)
        runner.launch("summa_host", np.int16(0), np.int16(1), nonblock=False)
        res_single = hc.read_result(runner, sym_res, P, Mt, Nt, args.fp16_format, args.out_f32)

        runner.launch("summa_host", np.int16(warmup), np.int16(repeat), nonblock=False)
        res_repeat = hc.read_result(runner, sym_res, P, Mt, Nt, args.fp16_format, args.out_f32)

        time_u32 = np.zeros(P * P * 3, dtype=np.uint32)
        runner.memcpy_d2h(time_u32, sym_time, 0, 0, P, P, 3, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_32BIT,
                          order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    finally:
        runner.stop()

    x_f64 = x_f32.astype(np.float64)
    w_f64 = w_f32.astype(np.float64)
    ref_f64 = x_f64 @ w_f64
    abs_dot = np.abs(x_f64) @ np.abs(w_f64)
    exact = (args.input_mode == "dyadic") and args.out_f32 and (K <= 128)

    label = f"SUMMA {cfg}"
    hc.check_accuracy(res_single, ref_f64, abs_dot, args.fp16_format, args.out_f32,
                      K, f"{label} iter1", exact=exact)
    hc.check_accuracy(res_repeat, ref_f64, abs_dot, args.fp16_format, args.out_f32,
                      K, f"{label} after({warmup}+{repeat})", exact=exact)
    if not np.array_equal(res_single, res_repeat):
        raise AssertionError(f"[{label}] output differed between single and repeated run")

    stats = hc.decode_timing_u32(time_u32.reshape(P, P, 3), repeat)
    flops = 2.0 * float(M) * float(K) * float(N)
    print(f"[{label}] P={P} M={M} K={K} N={N} Kt_sub={kt_sub} warmup={warmup} repeat={repeat}", flush=True)
    hc.print_timing(label, stats, flops, is_device=is_device)
    print("SUCCESS!", flush=True)


if __name__ == "__main__":
    main()
