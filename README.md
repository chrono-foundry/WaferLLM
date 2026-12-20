# WaferLLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Cerebras_WSE--3_%7C_SDK_2.10.0-informational.svg)](https://www.cerebras.ai/developers/sdk-request)
[![Website](https://img.shields.io/badge/Chrono_Foundry-chronofoundry.ai-black.svg)](https://chronofoundry.ai)

WaferLLM is an open-source suite of wafer-scale kernels and LLM inference reference implementations for Cerebras WSE-3 (Cerebras SDK 2.10.0), maintained by [Chrono Foundry](https://chronofoundry.ai).

## Modules

| Module | Description | Status | Guide |
|---|---|---|---|
| `kernels/MeshGEMM` | Matrix multiplication (`C = X * W`) on a `P x P` PE grid using a folded 2-hop ring | Optimized | [README](kernels/MeshGEMM/README.md) |
| `kernels/MeshGEMV` | Matrix-vector multiplication (`res = X * W`) using a skewed binomial-tree column allreduce | Optimized | [README](kernels/MeshGEMV/README.md) |
| `kernels/SUMMA` | Matrix multiplication (`C = X * W`) using alternating 1D row and column broadcasts | Optimized | [README](kernels/SUMMA/README.md) |
| `Prefill` | End-to-end transformer prefill prototype migrated to WSE-3 | Under optimization | [README](Prefill/README.md) |
| `Decode` | End-to-end transformer decode prototype migrated to WSE-3 | Under optimization | [README](Decode/README.md) |

The three kernels under `kernels/` are optimized reference implementations for WSE-3, and each kernel README reports measured performance at `P = 256` (`4096` scale). For higher-performance production implementations, see [Production and enterprise solutions](#production-and-enterprise-solutions). `Prefill` and `Decode` are currently undergoing WSE-3 optimization.

## Quick start

Requirements: [Cerebras SDK 2.10.0](https://www.cerebras.ai/developers/sdk-request), Python 3.8+, and a Cerebras WSE-3 system or the SDK simulator (32 GB+ host RAM recommended). The original OSDI '25 evaluation ran on WSE-2 and SDK 1.x; this codebase targets WSE-3 and SDK 2.10.0.

Each kernel under `kernels/` is self-contained with `run_sim.sh`, `run_device.sh`, and `benchmark.sh`. For example, with `MeshGEMM`:

```bash
cd kernels/MeshGEMM
./run_sim.sh 4 64 64 64             # Small-grid correctness check on the simulator
./run_device.sh 256 4096 4096 4096  # Run on WSE-3
./benchmark.sh                      # Standard 4096^3 WSE-3 benchmark
```

See each module's README in the table above for parameters, constraints, and WSE-3 measurements. Build and run artifacts (`out_<cfg>/`, `compile_out/`, `log/`) are created inside each module directory and are git-ignored.

## Production and enterprise solutions

This repository provides open-source reference implementations for wafer-scale inference. For production workloads, [Chrono Foundry](https://chronofoundry.ai) develops commercial wafer-scale inference systems with deeper optimizations and broader scaling that achieve significantly higher throughput and lower latency, up to an order of magnitude depending on the workload. Visit [chronofoundry.ai](https://chronofoundry.ai) for production deployment, evaluation, or partnership inquiries.

## Research and publications

WaferLLM is maintained by a systems and architecture team working across wafer-scale kernels, compilers, runtimes, and routing. Below are our peer-reviewed papers in this area:

| Paper | Venue | Summary | Link |
|---|---|---|---|
| **WaferLLM** | OSDI '25 | Introduces a wafer-scale LLM inference system guided by the PLMR hardware model, combining wafer-scale parallelism with mesh-native `MeshGEMM` and `MeshGEMV` primitives across hundreds of thousands of on-chip cores. | [arXiv](https://arxiv.org/abs/2502.04563) |
| **MeshRT** | SOSP '26 | Achieves low latency and high throughput for dynamic LLM inference (batching and MoE) on wafer-scale accelerators by compiling runtime dynamism into decentralized, asynchronous per-core schedules. | [arXiv](https://arxiv.org/abs/2611.08508) |
| **Wavel** | SOSP '26 | Compiles workloads for wafer-scale accelerators using `MeshIR`, locality-preserving `CUT` and `TUNE` primitives, and physical cost-guided pruning to build executable placement, layout, and execution schedules. | [ACM DL](https://doi.org/10.1145/3830418.3843884) |
| **DLR** | ASPLOS '27 | Introduces Defect-driven Locality-preserving Routing, decomposing a defective wafer mesh into defect-free submeshes linked by a virtual spanning tree to reach 100% healthy-PE utilization with minimal virtual-channel overhead. | [ACM DL](https://doi.org/10.1145/3845814.3850067) |

<details>
<summary>BibTeX citations</summary>

```bibtex
@inproceedings{he2025waferllm,
  author    = {He, Congjie and Huang, Yeqi and Mu, Pei and Miao, Ziming and Xue, Jilong and Ma, Lingxiao and Yang, Fan and Mai, Luo},
  title     = {{WaferLLM}: Large Language Model Inference at Wafer Scale},
  booktitle = {19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)},
  pages     = {257--273},
  year      = {2025},
  month     = jul,
  address   = {Boston, MA},
  isbn      = {978-1-939133-47-2},
  publisher = {USENIX Association},
  url       = {https://www.usenix.org/conference/osdi25/presentation/he}
}

@inproceedings{he2026meshrt,
  author    = {He, Congjie and Xu, Le and Lu, Zhan and Huang, Yeqi and Xiao, Haocheng and Deng, Cheng and Ma, Lingxiao and Miao, Ziming and Yang, Fan and Mai, Luo},
  title     = {{MeshRT}: Compile-Time Governed Wafer-Scale Runtime for Low-Latency High-Throughput Inference},
  booktitle = {Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles},
  series    = {SOSP '26},
  pages     = {1122--1138},
  year      = {2026},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3830418.3843856},
  url       = {https://doi.org/10.1145/3830418.3843856}
}

@inproceedings{huang2026wavel,
  author    = {Huang, Yeqi and He, Congjie and Xiao, Haocheng and Ye, Yanwei and Wang, Yi-Chieh and Song, Boyao and Deng, Yangshen and Miao, Ziming and Ma, Lingxiao and Yang, Fan and Mai, Luo},
  title     = {{Wavel}: A Fast and Efficient Compilation System for Wafer-Scale Accelerators},
  booktitle = {Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles},
  series    = {SOSP '26},
  pages     = {1107--1121},
  year      = {2026},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3830418.3843884},
  url       = {https://doi.org/10.1145/3830418.3843884}
}

@inproceedings{wang2027dlr,
  author    = {Wang, Yi-Chieh and He, Congjie and Xiao, Haocheng and Grot, Boris and Mai, Luo},
  title     = {{DLR}: Efficient Defect-Tolerant Routing at Wafer Scale},
  booktitle = {Proceedings of the 32nd ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1},
  series    = {ASPLOS '27},
  pages     = {253--267},
  year      = {2027},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3845814.3850067},
  url       = {https://doi.org/10.1145/3845814.3850067}
}
```

</details>

## License

This project is licensed under the Apache License 2.0. See [LICENSE](./LICENSE) for details.

## Contact

For bug reports and technical questions, please [open an issue on GitHub](https://github.com/chrono-foundry/WaferLLM/issues). For commercial or partnership inquiries, visit [chronofoundry.ai](https://chronofoundry.ai).

## Acknowledgments

This work is made possible through funding, hardware, and technical support from the University of Edinburgh, the Edinburgh International Data Facility (EIDF), the Edinburgh Parallel Computing Centre (EPCC), and the Cerebras teams.
