# COB GEMM

COB is a C library for multiplying two FP32 matrices on **one CPU thread**. It computes **C = A × B** in row-major order on Apple Silicon, Arm64 and x86-64. You can give each matrix its own row stride and reuse packed inputs.

[Build and run](#build-and-run) · [C API](#c-api) · [Performance](#how-fast-is-it) · [Kernel design](docs/kernels.md) · [Research archive](docs/audits/README.md)

## Build and run

With Make and a C11 compiler, build the library tests and benchmark, then try a square and a rectangle.

```sh
make
make test
./build/cob_gemm_bench 512
./build/cob_gemm_bench 832x960x896
```

Dimensions are **M × N × K**. The rectangular example multiplies an 832 × 896 matrix by an 896 × 960 matrix.

## C API

Save the following as `example.c`. It multiplies a 2 × 3 matrix by a 3 × 2 matrix and returns zero if all four answers match.

```c
#include "cob_gemm.h"

int main(void) {
    float a[6] = {1, 2, 3, 4, 5, 6};
    float b[6] = {7, 8, 9, 10, 11, 12};
    float c[4];

    cob_sgemm_rowmajor(2, 2, 3, a, 3, b, 2, c, 2);
    return c[0] == 58 && c[1] == 64 && c[2] == 139 && c[3] == 154 ? 0 : 1;
}
```

Build and install the static library and header locally, then compile the example.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
cmake --install build-release --prefix "$PWD/build/install"
cc -std=c11 example.c -Ibuild/install/include -Lbuild/install/lib -lcob_matmul -lm -o build/example
./build/example
```

The stride after each pointer counts floats. COB overwrites C and leaves its row padding alone. See the [public header](include/cob_gemm.h) for the contract and [packing example](docs/kernels.md#reusing-inputs) for repeated products.

## How fast is it?

On an **Apple M5 Max**, `6617064` led **90 of 90** shapes in each of four warm runs on one thread. All 90 sizes were known during tuning. The newer build, `29b200a`, fixed cancellation errors found later. **The 90-shape result belongs to the earlier build.**

| Build | What the measurements showed |
|---|---|
| [`6617064` · Speed](docs/audits/2026-12-13-apple/follow-up.md) | 15.4% higher throughput than the fastest of 14 rival configurations per shape, by geometric mean. Four leads were under 1%. |
| [`6617064` · New sizes](docs/audits/2026-12-13-apple/follow-up.md#testing-new-dimensions) | Led 427 of 481 additional shapes against two or six rivals per shape. |
| [`29b200a` · Accuracy](docs/audits/2026-12-13-apple/release/accuracy.md) | Passed 23 suites, including all 1,016 products that failed the earlier build's cancellation test. The tests use a 0.002 absolute error cutoff. [FP32 rounding can exceed it.](docs/audits/2026-12-13-apple/release/accuracy.md#where-rounding-alone-exceeds-the-cutoff) |

![COB compared with the fastest rival on each of 90 shapes. Four leads were under one percent.](docs/figures/apple-single-thread-90.svg)

Other CPUs gave different results. On [Linux Arm Neoverse N2](docs/audits/2026-11-25-ranking/bf16-components/README.md), standalone COB led two of eight layouts. COB with sequential OpenBLAS led two more.

## Reproduce the benchmarks

The ranking times complete calls on compact, signed random FP32 matrices, including packing and writing C. [Check the archived results offline](docs/audits/README.md#check-the-saved-results-offline) or [run the comparison on an Apple Silicon Mac](tools/apple-rank/README.md).

[Benchmarking guide](docs/benchmarking.md) · [Results by CPU](docs/audits/2026-11-25-ranking/README.md) · [Optional checked INT8 on Linux](docs/checked-int8.md) · [Project status](docs/project-status.md) · [Optimization history](docs/optimization-timeline.md)

## License

COB uses the MIT license. The optional MaxMulSK-derived leaf uses Apache-2.0, and the Hopcroft–Kerr coefficient table uses BSD-2-Clause. The UCI handwriting fixtures are licensed under CC BY 4.0. [Dataset attribution](tools/world-rank/exact/fixtures/data/ATTRIBUTION.md) · [COB license](LICENSE) · [MaxMulSK license and notice](third_party/maxmulsk) · [Coefficient table and license](third_party/fast-matmul)
