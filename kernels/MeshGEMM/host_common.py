"""MeshGEMM host numerical, tiling, timing, and D2H helpers (numpy, imported only by launch.py)."""
import os
from pathlib import Path

import numpy as np

DEFAULT_FREQ_GHZ = (0.75, 1.10)
TSC_MASK = np.uint64((1 << 48) - 1)


def f32_to_bf16_u16(arr):
    """Round float32 values to bfloat16 (IEEE 754 round-to-nearest-even) as uint16."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    bits = x.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    safe_bits = np.where(is_nan, np.uint32(0), bits)
    lsb = (safe_bits >> np.uint32(16)) & np.uint32(1)
    rounded = (safe_bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_q = (bits >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_q, rounded).astype(np.uint16)


def bf16_u16_to_f32(u16_arr):
    """Widen bfloat16 bit patterns stored as uint16 to exact float32."""
    u32 = np.ascontiguousarray(u16_arr, dtype=np.uint16).astype(np.uint32)
    return (u32 << np.uint32(16)).view(np.float32)


def encode_fp16_u16(arr_f32, fmt):
    """Encode float32 array to uint16 bit patterns in bf16 or f16."""
    if fmt == "bf16":
        return f32_to_bf16_u16(arr_f32)
    if fmt == "f16":
        return np.ascontiguousarray(arr_f32, dtype=np.float16).view(np.uint16).copy()
    raise ValueError(f"Unsupported fp16 format: {fmt!r}")


def decode_fp16_f32(u16_arr, fmt):
    """Decode uint16 bit patterns in bf16 or f16 to float32."""
    if fmt == "bf16":
        return bf16_u16_to_f32(u16_arr)
    if fmt == "f16":
        return np.ascontiguousarray(u16_arr, dtype=np.uint16).view(np.float16).astype(np.float32)
    raise ValueError(f"Unsupported fp16 format: {fmt!r}")


def pack_h2d_16bit(u16_arr):
    """Zero-extend each uint16 element into a uint32 word for MEMCPY_16BIT H2D."""
    return np.ascontiguousarray(u16_arr, dtype=np.uint16).ravel().astype(np.uint32)


def unpack_d2h_16bit(u32_arr):
    """Extract the low 16 bits of each uint32 word returned by MEMCPY_16BIT D2H."""
    return (np.asarray(u32_arr, dtype=np.uint32) & np.uint32(0xFFFF)).astype(np.uint16)


def generate_inputs(shape, rng, mode="centered"):
    """Generate float32 test inputs before quantization to bf16/f16."""
    if mode == "centered":
        return rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
    if mode == "positive":
        return rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    if mode == "dyadic":
        return (rng.integers(-4, 5, size=shape).astype(np.float32)) * np.float32(0.25)
    raise ValueError(f"Unsupported input mode: {mode!r}")


def tile_X(tensor_X, P, Mt, Kt):
    """Tile [P*Mt, P*Kt] into ROW_MAJOR (py, px, k, m) flat layout."""
    x1 = tensor_X.reshape(P, Mt, P, Kt)
    x2 = x1.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x2).ravel()


def tile_W(tensor_W, P, Kt, Nt):
    """Tile [P*Kt, P*Nt] into ROW_MAJOR (py, px, k, n) flat layout."""
    w1 = tensor_W.reshape(P, Kt, P, Nt)
    w2 = w1.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(w2).ravel()


def untile_res(res_1d, P, Mt, Nt, col_major_tile=True):
    """Untile ROW_MAJOR (py, px, ...) device output into [P*Mt, P*Nt].

    16-bit output and Mt >= Nt f32 output are stored per PE as [Nt, Mt]
    (col_major_tile=True). When --out-f32 is used with Mt < Nt, src/gemm_tile.csl
    accumulates directly in [Mt, Nt] (col_major_tile=False).
    """
    if col_major_tile:
        r = res_1d.reshape(P, P, Nt, Mt).transpose(0, 3, 1, 2)
    else:
        r = res_1d.reshape(P, P, Mt, Nt).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(r).reshape(P * Mt, P * Nt)


def decode_timing_u32(time_u32, repeat_times):
    """Decode raw packed 48-bit (start, end) TSC words into per-PE cycles/iter.

    Reads uint32 words directly and widens to uint64 before shifting to avoid
    float32 NaN payload rewriting and NumPy 2.x uint16 shift truncation.
    """
    if repeat_times <= 0:
        raise ValueError(f"repeat_times must be positive, got {repeat_times}")
    w = np.asarray(time_u32, dtype=np.uint32).astype(np.uint64)
    if w.ndim == 0 or w.shape[-1] != 3:
        raise ValueError(f"Expected trailing dimension 3, got shape {w.shape}")
    mask16 = np.uint64(0xFFFF)
    t0, t1, t2 = w[..., 0], w[..., 1], w[..., 2]
    start = (t0 & mask16) | (((t0 >> np.uint64(16)) & mask16) << np.uint64(16)) | ((t1 & mask16) << np.uint64(32))
    end = ((t1 >> np.uint64(16)) & mask16) | ((t2 & mask16) << np.uint64(16)) | (((t2 >> np.uint64(16)) & mask16) << np.uint64(32))
    delta = (end + np.uint64(1 << 48) - start) & TSC_MASK
    per_iter = delta.astype(np.float64) / float(repeat_times)
    return {
        "min": float(np.min(per_iter)),
        "median": float(np.median(per_iter)),
        "mean": float(np.mean(per_iter)),
        "max": float(np.max(per_iter)),
        "per_iter": per_iter,
    }


def _fmt_rate(flops, cycles, freq_ghz):
    if cycles <= 0.0:
        return "n/a"
    sec = cycles / (freq_ghz * 1e9)
    if sec < 1e-3:
        t_str = f"{sec * 1e6:.3f} us"
    else:
        t_str = f"{sec * 1e3:.4f} ms"
    tflops = flops / sec / 1e12
    if tflops >= 0.1:
        r_str = f"{tflops:.2f} TFLOP/s"
    else:
        r_str = f"{flops / sec / 1e9:.2f} GFLOP/s"
    return f"{t_str} ({r_str})"


def print_timing(label, stats, flops, is_device=False, freqs_ghz=DEFAULT_FREQ_GHZ):
    """Print per-PE cycle summary and, on hardware runs, reference clock conversions."""
    print(
        f"[{label}] cycles/iter (per-PE): "
        f"min={stats['min']:.2f}, median={stats['median']:.2f}, "
        f"mean={stats['mean']:.2f}, max={stats['max']:.2f}",
        flush=True,
    )
    if is_device:
        ref_cyc = stats["median"]
        max_cyc = stats["max"]
        for freq_ghz in freqs_ghz:
            print(
                f"[{label}] @ {freq_ghz:.2f} GHz (median/max): "
                f"{_fmt_rate(flops, ref_cyc, freq_ghz)} / "
                f"{_fmt_rate(flops, max_cyc, freq_ghz)}",
                flush=True,
            )
    else:
        print(f"[{label}] (simulator cycles are for functional check only, not WSE-3 timing)", flush=True)


def check_accuracy(actual_f32, ref_f64, abs_dot_f64, fmt, out_f32, inner_dim, label,
                   exact=False):
    """Validate device output against an f64 reference with strict finite and ULP bounds."""
    actual = np.asarray(actual_f32, dtype=np.float64)
    if not np.all(np.isfinite(actual)):
        bad = int(np.size(actual) - np.count_nonzero(np.isfinite(actual)))
        raise AssertionError(f"[{label}] {bad} non-finite value(s) in device output")
    if not np.all(np.isfinite(ref_f64)):
        raise AssertionError(f"[{label}] non-finite value in reference")

    err = np.abs(actual - ref_f64)
    rel = err / np.maximum(np.abs(ref_f64), 1e-3)

    if exact:
        tol = np.zeros_like(ref_f64)
    else:
        if out_f32:
            eps_out = 0.0
            floor_abs = 1e-7
        elif fmt == "bf16":
            eps_out = float(2.0 ** -7)
            floor_abs = 1e-30
        elif fmt == "f16":
            eps_out = float(2.0 ** -10)
            floor_abs = 6.1e-5
        else:
            raise ValueError(f"Unsupported fmt: {fmt!r}")
        # Allow 1 ULP of output rounding (accounting for tie flips) plus f32
        # accumulation drift bounded by 8 * sqrt(K) * eps_f32 * |X|@|W|.
        acc_bound = 8.0 * np.sqrt(float(inner_dim)) * (2.0 ** -23) * abs_dot_f64
        tol = 1.05 * eps_out * (np.abs(ref_f64) + acc_bound) + acc_bound + floor_abs

    max_abs = float(err.max())
    max_rel = float(rel.max())
    worst = tuple(int(i) for i in np.unravel_index(int(np.argmax(err - tol)), err.shape))
    print(
        f"[{label}] max_abs={max_abs:.6g}, max_rel={max_rel:.6g}, "
        f"worst_idx={worst}, actual={actual[worst]:.6g}, ref={ref_f64[worst]:.6g}, "
        f"tol={tol[worst]:.6g}",
        flush=True,
    )
    if np.any(err > tol):
        n_bad = int(np.count_nonzero(err > tol))
        raise AssertionError(
            f"[{label}] accuracy check failed at {n_bad} element(s); "
            f"worst {worst}: actual={actual[worst]!r}, ref={ref_f64[worst]!r}, "
            f"err={err[worst]!r} > tol={tol[worst]!r}"
        )


def resolve_runtime_paths(kernel_dir, name, cmaddr, runtime_dir):
    """Return (artifact_path, chdir_target_or_None) for SdkRuntime."""
    if cmaddr:
        return name, None
    art = Path(name)
    if not art.is_absolute():
        build_env = os.environ.get("CSL_BUILD_DIR")
        cand = (Path(build_env) / art).resolve() if build_env else None
        if cand is not None and cand.is_dir():
            art = cand
        else:
            art = (Path(kernel_dir) / art).resolve()
    if not art.is_dir():
        raise SystemExit(f"Host: {art} not found — run compile.py --mode sim first")
    raw_rdir = runtime_dir or os.environ.get("CSL_RUNTIME_DIR")
    if raw_rdir:
        rp = Path(raw_rdir)
        rdir = rp.resolve() if rp.is_absolute() else (Path(kernel_dir) / rp).resolve()
    else:
        rdir = art
    rdir.mkdir(parents=True, exist_ok=True)
    return str(art), str(rdir)


def assign_id(pc, P):
    """Return (send_id, recv_id) on the forward folded 2-hop ring for even P >= 4."""
    if P < 4 or P % 2 != 0:
        raise ValueError(f"assign_id requires even P >= 4, got {P}")
    if not (0 <= pc < P):
        raise ValueError(f"pc={pc} out of range [0, {P})")
    p1 = pc + 1
    if p1 % 2 == 0:
        send_id = p1 - 2
        recv_id = p1 + 2
    else:
        send_id = p1 + 2
        recv_id = p1 - 2
    if p1 == 1:
        send_id, recv_id = 3, 2
    elif p1 == 2:
        send_id, recv_id = 1, 4
    if p1 == P - 1:
        send_id, recv_id = P, P - 3
    elif p1 == P:
        send_id, recv_id = P - 2, P - 1
    return send_id - 1, recv_id - 1


def shuffle_weights_for_ring(tensor_W_u16, P, Kt, Nt):
    """Pre-permute K-blocks of W so step 0 matches the skewed X tiles on each row."""
    ind = np.zeros((P, P), dtype=np.int64)
    for j in range(P):
        ind[0, j] = j
        _, ind[1, j] = assign_id(j, P)
        for i in range(2, P):
            if (i - 1) % 2 == 0:
                _, ind[i, j] = assign_id(int(ind[i - 2, j]), P)
            else:
                ind[i, j], _ = assign_id(int(ind[i - 2, j]), P)
    blocks = tensor_W_u16.reshape(P, Kt, P, Nt)
    shuffled = blocks[ind, :, np.arange(P)[None, :], :]
    return np.ascontiguousarray(shuffled.transpose(0, 2, 1, 3)).reshape(P * Kt, P * Nt)


def make_inputs(P, M, K, N, fmt, input_mode="centered", seed=2025):
    """Return quantized (X_u16, W_u16, W_shuffled_u16, X_f32, W_f32)."""
    rng = np.random.default_rng(seed)
    x_raw = generate_inputs((M, K), rng, mode=input_mode)
    w_raw = generate_inputs((K, N), rng, mode=input_mode)
    x_u16 = encode_fp16_u16(x_raw, fmt)
    w_u16 = encode_fp16_u16(w_raw, fmt)
    w_shuf_u16 = shuffle_weights_for_ring(w_u16, P, K // P, N // P)
    x_f32 = decode_fp16_f32(x_u16, fmt)
    w_f32 = decode_fp16_f32(w_u16, fmt)
    return x_u16, w_u16, w_shuf_u16, x_f32, w_f32


def read_result(runner, sym_res, P, Mt, Nt, fmt, out_f32):
    """Copy the per-PE output symbol back from the device and untile to [P*Mt, P*Nt]."""
    from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
        MemcpyDataType, MemcpyOrder,
    )

    col_major = (not out_f32) or (Mt >= Nt)
    if out_f32:
        buf = np.zeros(P * P * Mt * Nt, dtype=np.float32)
        runner.memcpy_d2h(buf, sym_res, 0, 0, P, P, Mt * Nt, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_32BIT,
                          order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        return untile_res(buf, P, Mt, Nt, col_major_tile=col_major)
    buf_u32 = np.zeros(P * P * Mt * Nt, dtype=np.uint32)
    runner.memcpy_d2h(buf_u32, sym_res, 0, 0, P, P, Mt * Nt, streaming=False,
                      data_type=MemcpyDataType.MEMCPY_16BIT,
                      order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    res_u16 = unpack_d2h_16bit(buf_u32)
    return untile_res(decode_fp16_f32(res_u16, fmt), P, Mt, Nt, col_major_tile=True)
