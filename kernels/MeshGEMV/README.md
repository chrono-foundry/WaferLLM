# MeshGEMV

Computes $\text{res}[1, N] = X[1, M] \cdot W[M, N]$ on a $P \times P$ WSE-3 PE grid ($P \ge 1$) using Cerebras SDK 2.10.0 and a skewed binomial-tree column allreduce (replicated across all `P` rows). Inputs default to `bf16` (`f16` also supported) with `f32` accumulation and allreduce, casting to 16-bit once outside the timed loop unless `--out-f32` is set. See `src/` header comments for implementation details.

## Usage

```bash
./run_sim.sh 4 64 64          # Simulator (small grids; correctness only)
./run_device.sh 256 4096 4096 # Real WSE-3 via SdkCompiler and SdkLauncher
./benchmark.sh                # Standard 4096x4096 device run (writes to log/)
```

Optional flags forwarded by `run_sim.sh` and `run_device.sh`: `--fp16-format bf16|f16`, `--out-f32`, `--warmup`, and `--repeat`. Both simulator and device runs check every `(P, N)` entry of the initial single run and post-repeat output against an `f64` reference and verify all `P` rows are bit-identical and unchanged across repeats.

## Constraints

- $P \ge 1$, with the generated column tree fitting in user colors `0..19` (checked at compile time).
- $M$ and $N$ divisible by $P$ (`Mt = M / P`, `Nt = N / P`), with `Nt <= 32766` and `Mt * Nt <= 24576`.
- `0 <= warmup <= 32767` and `1 <= repeat <= 32767`.

## Performance (`P = 256`)

Measured on WSE-3 at `M = N = 4096` (`bf16` inputs, `f32` accumulation and allreduce, 16-bit output, `warmup = 10`, `repeat = 100`):

| Config | Cycles/iter (`min / median / max`) | `@ 0.75 GHz` (`median / max`) | `@ 1.10 GHz` (`median / max`) | Linked SRAM/PE (`min-max`) |
|---|---:|---|---|---:|
| default | `789.13 / 789.14 / 790.16` | `1.052 us (31.89 TFLOP/s)` / `1.054 us (31.85 TFLOP/s)` | `0.717 us (46.77 TFLOP/s)` / `0.718 us (46.71 TFLOP/s)` | `5,600-5,680 B` (`5.47-5.55 KiB`) |
