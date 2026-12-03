# HACKE: Hardware Aware Compute Kernel Engine

HACKE is a transparent, modular, and dependency-free high-performance dense linear algebra compute engine written from scratch in modern C++ (C++20).

The engine focuses on optimizing double-precision General Matrix Multiplication (`DGEMM`: $C = A \times B$) on modern x86-64 architectures. Rather than relying on opaque, assembly-heavy vendor libraries like Intel oneMKL or OpenBLAS, HACKE systematically bridges the gap between a naive triple-loop baseline and theoretical peak hardware throughput through four readable, hardware-sympathetic vertical slices.

## Architectural Motivation: Defeating the Memory Wall

Modern x86-64 processors equipped with 256-bit AVX2 and Fused Multiply-Add (FMA) pipelines (such as the AMD Ryzen 7 PRO 8840HS, rated at **81.6 GFLOPS FP64 single-core peak** at 5.1 GHz with 16 DP FLOPs/cycle) have massive compute throughput. However, a naive $O(N^3)$ matrix multiplication implementation routinely achieves less than **1%–5% of theoretical peak FLOPS**.

This bottleneck occurs because standard column-wise traversal of matrix $B$ steps through memory with a stride of $N$ doubles. For large matrices, every inner-loop iteration jumps across memory addresses separated by kilobytes, causing catastrophic **spatial locality failure**, **64-byte cache line waste** (fetching 8 doubles only to use 1), and **TLB thrashing**. The CPU functional units spend the vast majority of execution time stalled waiting on main DRAM fetches (\~60–100 ns latency) rather than computing in L1d cache (\~1–2 ns latency).

HACKE eliminates this bottleneck step-by-step using the GotoBLAS / BLIS analytical cache-hierarchy methodology.

## Target Hardware Reference (AMD Ryzen 7 PRO 8840HS)

Cache capacity boundaries used to evaluate working-set spillovers across matrix dimensions ($N \times N$ in FP64):

* **L1 Data Cache (32 KB):** Spillover threshold around $N \approx 36$

* **L2 Cache (1 MB):** Spillover threshold around $N \approx 208$

* **L3 Cache (16 MB):** Spillover threshold around $N \approx 836$

* **Single-Core Theoretical Peak (FP64):** `81.6 GFLOPS`

## Implementation Progress & Optimization Roadmap

### Phase 1: Baseline Suite, Verification Oracle & Telemetry Pipeline (Completed)

* **Flat 1D Memory Representation (`src/matrix.hpp`):** Replaces pointer-chasing 2D heap allocations with contiguous row-major `std::vector<double>` storage (`index = row * n + col`) and exposes `raw_data()` pointers for future packing and SIMD intrinsics.

* **Deterministic Initialization (`src/kernels.cpp`):** Populates test matrices using a seeded Mersenne Twister (`std::mt19937(42)`) for scientific reproducibility.

* **Epsilon Verification Oracle (`src/main.cpp`):** Validates optimized kernels against the naive reference baseline via `matrixVerifier` using a floating-point tolerance (`1e-6`) to account for non-associative IEEE-754 rounding across reordered summation paths.

* **Monotonic Telemetry & Automated Reporting:** Measures execution latency via `std::chrono::steady_clock`, emits CSV telemetry (`N,seconds,gflops,pct_peak`), sweeps $N \in [16..2048]$ (powers of two plus $1.5\times$ midpoints), and renders multi-page Matplotlib PDF reports against L1d/L2/L3 cache boundaries.

### Phase 2: Cache Loop Tiling & Loop Reordering (In Progress — Single-Level Completed)

* **5-Loop 2D Spatial Tiling (Intermediate Experiment):** Tiled the output matrix $C$ into `blockSize` sub-blocks while leaving the $k$ reduction loop un-tiled (`0..N`). Empirical benchmarks confirmed virtually zero gain over the naive baseline (`0.251 GFLOPS` vs. `0.251 GFLOPS` at $N=1024$; `0.188 GFLOPS` vs. `0.200 GFLOPS` at $N=2048$) because un-tiled $k$ still streams full columns of $B$ across memory strides, evicting L1d cache lines before reuse.

* **6-Loop 3D Cache-Blocked `i-k-j` Kernel (`src/tiledGemm.cpp`):** Tiled all three iteration dimensions (`row`, `col`, `kTile` with `blockSize = 64` and `std::min` edge clamping for non-multiples like $N=16$), hoisted `A(blockRow, k)` into a register scalar (`aVal`), and swapped the inner loops to `i-k-j` order so $B(k, \text{blockCol})$ and $C(\text{blockRow}, \text{blockCol})$ stream sequentially along contiguous cache lines. This **more than doubled throughput at** $N=2048$ (`42.11 s` / `0.408 GFLOPS` vs. `86.01 s` / `0.200 GFLOPS`).

* **Next Step (Multi-Level Tiling):** Extend single-level tiling into hierarchical L1/L2/L3 macro-blocks ($M_c, K_c, N_c$).

### Phase 3: Contiguous Memory Packing & Alignment (Planned)

* Allocate 64-byte cache-line-aligned working buffers (`packA` and `packB`) managed via custom C++ RAII wrappers.

* Reorganize strided matrix sub-views into sequential unit-stride memory panels prior to execution, ensuring 100% cache line utilization and hardware prefetcher synergy while eliminating TLB misses.

### Phase 4: Explicit AVX2 / FMA Register Micro-Kernel (Planned)

* Implement a register-blocked inner micro-kernel ($M_r \times N_r$, e.g., `6x8` or `8x6` in FP64) using explicit `<immintrin.h>` intrinsics (`__m256d`).

* Maximize arithmetic intensity by pinning output sub-tiles inside `ymm0–ymm15` vector registers, streaming packed panels via `_mm256_load_pd` and `_mm256_set1_pd`, and executing parallel fused multiply-adds via `_mm256_fmadd_pd`.

## Repository Structure

```text
hacke/
├── CMakeLists.txt              # C++20 build configuration
├── README.md                   # Project documentation, telemetry log & profiling commands
├── .gitignore                  # Excludes build artifacts, local Python scripts, CSVs & PDFs
├── include/
├── src/
│   ├── matrix.hpp              # Contiguous 1D row-major Matrix container class
│   ├── kernels.hpp             # Internal kernel & helper declarations
│   ├── kernels.cpp             # Naive DGEMM, Mersenne Twister RNG, and matrix utilities
│   ├── tiledGemm.cpp           # 6-loop cache-tiled (i-k-j) DGEMM implementation
│   └── main.cpp                # CLI benchmark driver & epsilon verification oracle
└── build/                      # Out-of-source CMake build directory (git-ignored)
```

*(Note: Local Python benchmark/plotting scripts `*.py`, raw telemetry `*.csv`, and generated reports `*.pdf` are excluded from version control via `.gitignore`.)*

## Toolchain & Build Instructions

HACKE targets Linux using GCC 13+ and CMake 3.16+.

### 1. Install Dependencies

```bash
sudo apt update && sudo apt install -y build-essential cmake gdb python3-pandas python3-matplotlib
```

### 2. Configure and Build

Using CMake:

```bash
mkdir -p build && cd build
cmake ..
make
```

Or compiling directly with `g++`:

```bash
mkdir -p build && g++ -std=c++20 -O2 -Iinclude src/main.cpp -o build/matrix_app
```

*(For memory and bounds debugging during development, compile with `-O1 -g -fsanitize=address,undefined`.)*

### 3. Run Single Benchmark or Full Automated Sweep

Run the compiled binary directly for a specific matrix dimension `N` (defaults to `256` if omitted):

```bash
./build/matrix_app 1024
```

Or run the full automated sweep across `N = 16` to `2048` and generate the PDF reports using your local scripts:

```bash
python3 benchmark.py
python3 plot_results_tiled_gemm.py
```

## Hardware Cache Profiling (`perf`)

To empirically verify cache eviction reductions across Phases 1 through 4, run the binary under Linux `perf`:

```bash
perf stat -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses ./build/matrix_app 1024
```

## Empirical Performance Log (AMD Ryzen 7 PRO 8840HS)

| Phase | Kernel Variant | Matrix Size (`N`) | Execution Time (s) | Throughput (GFLOPS) | % Peak (81.6 GFLOPS) | L1d Miss Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1.1** | Naive `(i, j, k)` | 1024 | 8.543 | 0.251 | 0.308% | TBD |
| **1.1** | Naive `(i, j, k)` | 2048 | 86.015 | 0.200 | 0.245% | TBD |
| **2.0a** | Semi-Tiled 5-Loop (2D `C` only, `B=32`) | 1024 | 8.981 | 0.239 | 0.293% | TBD |
| **2.0a** | Semi-Tiled 5-Loop (2D `C` only, `B=32`) | 2048 | 91.469 | 0.188 | 0.230% | TBD |
| **2.0b** | Cache Tiled 6-Loop `(i, k, j)` (`B=64`) | 1024 | 5.170 | 0.415 | 0.509% | TBD |
| **2.0b** | Cache Tiled 6-Loop `(i, k, j)` (`B=64`) | 2048 | 42.107 | 0.408 | 0.500% | TBD |
| **3.0** | GotoBLAS Packed | 1024 | TBD | TBD | TBD | TBD |
| **4.0** | AVX2 + FMA Micro-Kernel | 1024 | TBD | TBD | TBD | TBD |
