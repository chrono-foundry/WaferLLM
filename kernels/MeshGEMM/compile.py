#!/usr/bin/env python3
"""Unified compile entry for MeshGEMM (WSE-3, SDK 2.10.0, stdlib only)."""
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


def cfg_name(P, Mt, Kt, Nt, fp16_format="bf16", out_f32=False):
    return f"{P}_{Mt}_{Kt}_{Nt}_{fp16_format}" + ("_f32out" if out_f32 else "")


def require_positive(name, value):
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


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


def resolve_output_dir(mode, cfg, explicit=None):
    """Resolve build directory, nesting sim outputs at $CSL_BUILD_DIR/out_<cfg>."""
    if explicit:
        p = Path(explicit)
        return p.resolve() if p.is_absolute() else (HERE / p).resolve()
    env_dir = os.environ.get("CSL_BUILD_DIR")
    if env_dir:
        base = Path(env_dir)
        return (base / f"out_{cfg}" if mode == "sim" else base).resolve()
    return (HERE / (f"out_{cfg}" if mode == "sim" else "compile_out")).resolve()


def parse_args():
    ap = argparse.ArgumentParser(description="Compile MeshGEMM (WSE-3, SDK 2.10.0)")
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
    ap.add_argument("--P", type=int, required=True, help="Grid side length (even P >= 4)")
    ap.add_argument("--Mt", type=int, required=True, help="Per-PE rows of X")
    ap.add_argument("--Kt", type=int, required=True, help="Per-PE contraction dimension")
    ap.add_argument("--Nt", type=int, required=True, help="Per-PE columns of W")
    return ap.parse_args()


def main():
    args = parse_args()
    P, Mt, Kt, Nt = args.P, args.Mt, args.Kt, args.Nt
    if P < 4 or P % 2 != 0:
        raise ValueError(f"MeshGEMM requires even P >= 4, got {P}")
    require_positive("Mt", Mt)
    require_positive("Kt", Kt)
    require_positive("Nt", Nt)
    if (Mt * Kt) % 2 != 0:
        raise ValueError(f"Mt * Kt={Mt * Kt} must be even")
    if (Kt * Nt) % 2 != 0:
        raise ValueError(f"Kt * Nt={Kt * Nt} must be even")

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

    if args.channels is None:
        ch = 4 if (args.mode == "device" and P >= 4) else 1
    else:
        ch = args.channels
    require_positive("channels", ch)
    if ch > P:
        raise ValueError(f"channels={ch} exceeds program height {P}")

    cfg = cfg_name(P, Mt, Kt, Nt, args.fp16_format, args.out_f32)
    output_dir = resolve_output_dir(args.mode, cfg, args.output_dir)
    out_target = output_dir if args.mode == "sim" else "out"
    params = {
        "P": P,
        "Mt": Mt,
        "Kt": Kt,
        "Nt": Nt,
        "OUT_F32": 1 if args.out_f32 else 0,
    }
    params_str = ",".join(f"{k}:{int(v)}" for k, v in params.items())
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
        from cerebras.sdk.client import SdkCompiler  # pylint: disable=import-error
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
