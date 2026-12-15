# SUMMA

Computes $C[M, N] = X[M, K] \cdot W[K, N]$ on a $P \times P$ WSE-3 PE grid ($P \ge 1$) using Cerebras SDK 2.10.0 and alternating 1D row/column broadcasts. Inputs default to `bf16` (`f16` also supported) with `f32` accumulation and a 16-bit output cast outside the timed loop unless `--out-f32` is set. See `src/` header comments for implementation details.

## Usage

```bash
./run_sim.sh 4 64 64 64             # Simulator (small grids; correctness only)
./run_device.sh 256 4096 4096 4096  # Real WSE-3 via SdkCompiler and SdkLauncher
./benchmark.sh                      # Standard 4096^3 device run (writes to log/)
```

Optional flags forwarded by `run_sim.sh` and `run_device.sh`: `--kt-sub` (splits `Kt` into smaller micro-panels to reduce receive scratch), `--fp16-format bf16|f16`, `--out-f32`, `--warmup`, and `--repeat`. Both simulator and device runs check the initial single run and the post-repeat output against an `f64` reference and verify bit-exact repeatability.

## Constraints

- $P \ge 1$, with $M$, $K$, and $N$ divisible by $P$ (`Mt = M / P`, `Kt = K / P`, `Nt = N / P`).
- `1 <= Kt_sub <= Kt`, `Kt % Kt_sub == 0`, and `P * (Kt / Kt_sub) <= 65534`.
- `Mt * Kt_sub` and `Kt_sub * Nt` must be even (at most `32766` 32-bit wavelets each); `min(Mt, Nt) <= 127`.
- `0 <= warmup <= 32767` and `1 <= repeat <= 32767`.
- Larger tiles link within `48 KiB/PE` SRAM at `P = 256` with `--kt-sub` (`48x48x48 --kt-sub 16`: `38.05 KiB/PE`; `64x64x64 --kt-sub 8 --out-f32`: `45.48 KiB/PE`).

## Performance (`P = 256`)

Measured on WSE-3 at `M = K = N = 4096` (`bf16` inputs, `f32` accumulation, 16-bit output, `warmup = 10`, `repeat = 100`):

| Config | Cycles/iter (`min / median / max`) | `@ 0.75 GHz` (`median / max`) | `@ 1.10 GHz` (`median / max`) | Linked SRAM/PE |
|---|---:|---|---|---:|
| default | `745,036.96 / 745,052.86 / 745,067.84` | `993.404 us (138.35 TFLOP/s)` / `993.424 us (138.35 TFLOP/s)` | `677.321 us (202.92 TFLOP/s)` / `677.334 us (202.91 TFLOP/s)` | `15,648 B` (`15.28 KiB`) |
