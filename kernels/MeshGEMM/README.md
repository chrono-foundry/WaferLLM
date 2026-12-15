# MeshGEMM

Computes $C[M, N] = X[M, K] \cdot W[K, N]$ on a $P \times P$ WSE-3 PE grid (even $P \ge 4$) using Cerebras SDK 2.10.0 and a folded 2-hop ring. Inputs default to `bf16` (`f16` also supported) with `f32` accumulation and a 16-bit output cast outside the timed loop unless `--out-f32` is set. See `src/` header comments for implementation details.

## Usage

```bash
./run_sim.sh 4 64 64 64             # Simulator (small grids; correctness only)
./run_device.sh 256 4096 4096 4096  # Real WSE-3 via SdkCompiler and SdkLauncher
./benchmark.sh                      # Standard 4096^3 device run (writes to log/)
```

Optional flags forwarded by `run_sim.sh` and `run_device.sh`: `--fp16-format bf16|f16`, `--out-f32`, `--warmup`, and `--repeat`. Both simulator and device runs check the initial single run and the post-repeat output against an `f64` reference and verify bit-exact repeatability.

## Constraints

- Even $P \ge 4$, with $M$, $K$, and $N$ divisible by $P$ (`Mt = M / P`, `Kt = K / P`, `Nt = N / P`).
- `Mt * Kt` and `Kt * Nt` must be even; `min(Mt, Nt) <= 127`.
- `0 <= warmup <= 32767` and `1 <= repeat <= 32767`.
- Links within `48 KiB/PE` SRAM up to `48x48x48` (`44.80 KiB/PE` default at `P = 256`); `64x64x64` exceeds per-PE SRAM.

## Performance (`P = 256`)

Measured on WSE-3 at `M = K = N = 4096` (`bf16` inputs, `f32` accumulation, 16-bit output, `warmup = 5`, `repeat = 50`):

| Config | Cycles/iter (`min / median / max`) | `@ 0.75 GHz` (`median / max`) | `@ 1.10 GHz` (`median / max`) | Linked SRAM/PE |
|---|---:|---|---|---:|
| default | `682,336.24 / 684,424.88 / 686,543.88` | `912.567 us (150.61 TFLOP/s)` / `915.392 us (150.14 TFLOP/s)` | `622.204 us (220.89 TFLOP/s)` / `624.131 us (220.21 TFLOP/s)` | `13,456 B` (`13.14 KiB`) |
