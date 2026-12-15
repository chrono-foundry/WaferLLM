#!/usr/bin/env python3
"""Unified compile entry for SUMMA (WSE-3, SDK 2.10.0, stdlib only)."""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WSE3_FABRIC_W = 762
WSE3_FABRIC_H = 1172
FABRIC_OFFSETS = "4,1"


def require_positive(name, value):
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def require_divisible(name, total, divisor):
    require_positive(name, total)
    require_positive("divisor", divisor)
    if total % divisor != 0:
        raise ValueError(f"{name}={total} must be divisible by {divisor}")


def require_even(name, value):
    if value % 2 != 0:
        raise ValueError(f"{name}={value} must be even")


def parse_fabric_dims(spec):
    if spec is None:
        return None
    parts = spec.split(",")
    if len(parts) != 2:
        raise ValueError(f"--fabric-dims must be W,H, got {spec!r}")
    fw, fh = int(parts[0]), int(parts[1])
    require_positive("fabric_w", fw)
    require_positive("fabric_h", fh)
    return fw, fh


def cfg_name(P, Mt, Kt, Nt, fp16_format, out_f32, kt_sub):
    return (
        f"{P}_{Mt}_{Kt}_{Nt}_{fp16_format}"
        + ("_f32out" if out_f32 else "")
        + (f"_ks{kt_sub}" if kt_sub != Kt else "")
    )


def resolve_output_dir(mode, cfg, explicit=None):
    """Resolve output directory.

    When CSL_BUILD_DIR is set and --output-dir is omitted, simulator outputs are
    nested at $CSL_BUILD_DIR/out_<cfg> so concurrent or device builds in a
    shared directory are never overwritten or deleted.
    """
    if explicit:
        p = Path(explicit)
        return p.resolve() if p.is_absolute() else (HERE / p).resolve()
    env_dir = os.environ.get("CSL_BUILD_DIR")
    if env_dir:
        base = Path(env_dir)
        return (base / f"out_{cfg}" if mode == "sim" else base).resolve()
    return (HERE / (f"out_{cfg}" if mode == "sim" else "compile_out")).resolve()


def parse_args():
    ap = argparse.ArgumentParser(description="Compile SUMMA (WSE-3, SDK 2.10.0)")
    ap.add_argument("--mode", choices=["sim", "device"], required=True,
                    help="sim: local cslc; device: remote SdkCompiler")
    ap.add_argument("--fp16-format", choices=["bf16", "f16"], default="bf16",
                    help="16-bit operand format selected for @fp16() (default: bf16)")
    ap.add_argument("--out-f32", action="store_true",
                    help="Export accumulated f32 output directly instead of casting to 16-bit")
    ap.add_argument("--fabric-dims", default=None,
                    help="Override --fabric-dims W,H (default: P+7,P+2 for sim; 762,1172 for device)")
    ap.add_argument("--channels", type=int, default=None,
                    help="Override memcpy --channels (default: 1 for sim; 4 for device when P>=4)")
    ap.add_argument("--output-dir", default=None,
                    help="Output directory (default: CSL_BUILD_DIR, out_<cfg>, or compile_out)")
    ap.add_argument("--P", type=int, required=True, help="Grid side length (P >= 1)")
    ap.add_argument("--Mt", type=int, required=True, help="Per-PE rows of X")
    ap.add_argument("--Kt", type=int, required=True, help="Per-PE contraction dimension")
    ap.add_argument("--Nt", type=int, required=True, help="Per-PE columns of W")
    ap.add_argument("--kt-sub", type=int, default=0,
                    help="Micro-panel K split dividing Kt (0 = Kt)")
    return ap.parse_args()


def main():
    args = parse_args()
    P, Mt, Kt, Nt = args.P, args.Mt, args.Kt, args.Nt
    require_positive("P", P)
    require_positive("Mt", Mt)
    require_positive("Kt", Kt)
    require_positive("Nt", Nt)
    if args.kt_sub < 0:
        raise ValueError(f"--kt-sub must be >= 0, got {args.kt_sub}")
    kt_sub = Kt if args.kt_sub == 0 else args.kt_sub
    require_divisible("Kt", Kt, kt_sub)
    require_even("Mt * Kt_sub", Mt * kt_sub)
    require_even("Kt_sub * Nt", kt_sub * Nt)
    if (Mt * kt_sub) // 2 > 32766 or (kt_sub * Nt) // 2 > 32766:
        raise ValueError("Micro-panel 32-bit wavelet count exceeds finite fabric extent 32766")
    if min(Mt, Nt) > 127:
        raise ValueError(f"min(Mt, Nt)={min(Mt, Nt)} must be <= 127")
    if P * (Kt // kt_sub) > 65534:
        raise ValueError("Total SUMMA broadcast steps P * (Kt / Kt_sub) must be <= 65534")

    fabric_dims = parse_fabric_dims(args.fabric_dims)
    if fabric_dims is None:
        fw, fh = (P + 7, P + 2) if args.mode == "sim" else (WSE3_FABRIC_W, WSE3_FABRIC_H)
    else:
        fw, fh = fabric_dims
    if fw < P + 7 or fh < P + 2:
        raise ValueError(
            f"fabric-dims {fw},{fh} too small for {P}x{P} program with memcpy "
            f"(need at least {P + 7},{P + 2})"
        )
    ch = (4 if (args.mode == "device" and P >= 4) else 1) if args.channels is None else args.channels
    require_positive("channels", ch)
    if ch > P:
        raise ValueError(f"channels={ch} exceeds program height {P}")

    cfg = cfg_name(P, Mt, Kt, Nt, args.fp16_format, args.out_f32, kt_sub)
    output_dir = resolve_output_dir(args.mode, cfg, args.output_dir)
    params = {
        "P": P,
        "Mt": Mt,
        "Kt": Kt,
        "Kt_sub": kt_sub,
        "Nt": Nt,
        "OUT_F32": 1 if args.out_f32 else 0,
    }
    params_str = ",".join(f"{k}:{int(v)}" for k, v in params.items())
    out_target = output_dir if args.mode == "sim" else "out"
    options = (
        f"--arch=wse3 --fabric-dims={fw},{fh} --fabric-offsets={FABRIC_OFFSETS} "
        f"--memcpy --channels={ch} --fp16-format={args.fp16_format} "
        f"--params={params_str} -o {shlex.quote(str(out_target))}"
    )

    t0 = time.monotonic()
    print(f"Start compiling [{cfg}]: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"options: {options}", flush=True)

    if args.mode == "sim":
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["cslc"] + shlex.split(options) + [str(HERE / "src" / "layout.csl")]
        subprocess.run(cmd, check=True)
    else:
        from cerebras.sdk.client import SdkCompiler  # pylint: disable=import-error,import-outside-toplevel
        output_dir.mkdir(parents=True, exist_ok=True)
        with SdkCompiler(
            resource_cpu=48000,
            resource_mem=64 << 30,
            disable_version_check=True,
        ) as compiler:
            artifact_id = compiler.compile(
                app_path=str(HERE / "src"),
                csl_main="layout.csl",
                options=options,
                out_path=str(output_dir),
            )
        artifact_file = output_dir / f"artifact_{cfg}.json"
        with open(artifact_file, "w", encoding="utf-8") as f:
            json.dump({"artifact_id": artifact_id}, f)
        print(f"artifact: {artifact_file}", flush=True)

    elapsed = time.monotonic() - t0
    print(f"End compiling [{cfg}]: {time.strftime('%Y-%m-%d %H:%M:%S')} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
