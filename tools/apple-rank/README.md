# Reproduce the Apple single-thread comparison

The [protocol](protocol.md) and three ranking lists predate the kernel changes. All dimensions are M, N, K. The test times one complete row-major FP32 multiply with fresh packing inside each call. Every method sees the same matrices, output address, thread, timing function and balanced schedule. This measures repeated calls with warm memory. A call to a cached prepacked interface would be a different workload.

## Build and run

Use an Apple Silicon Mac with SME2.1, Xcode with Apple clang and the macOS SDK, Git, Make, Python 3 and Homebrew OpenBLAS 0.3.34. The separate accuracy suite uses NumPy 2. Run from a clean checkout of the measured revision. Use two new directories on a local disk.

```sh
mkdir -p build
bash tools/apple-rank/build.sh build/field
bash tools/apple-rank/run.sh build/field build/measurements
python3 build/measurements/protocol/stress.py build/field > build/measurements/stress.csv
```

The build pulls pinned source revisions into the new field directory. For an offline build, supply absolute paths to clean checkouts of those commits in `MAXMULSK`, `MPGEMM`, `EIGEN`, `ULMBLAS`, `BLIS`, `KLEIDIAI`, `LIBXSMM_SOURCE` and `OPENBLAS_SOURCE`. Set `OPENBLAS_ROOT` to change the installed OpenBLAS prefix. Both COB revisions come from local Git objects. An explicit `COB_REF` builds the archived commit even in a working tree with outstanding changes. Use the run script from that same revision. The benchmark records source revisions, toolchain, binary hashes and a copy of the exact timing and scoring code.

The last argument to `run.sh` can optionally be `rank`, `controls` or `inference` to run a subset. The default runs all three groups. The ranking panels are `public`, `unseen` and `edges`. They use signed uniform inputs in [−0.5, 0.5). The build directory retains local sources and binaries.

Three control panels were added during development and scored separately. The `large` control repeats the 9344-square size from the earlier repository comparison. The `rotating` control uses nine layouts and signed values in [−1, 1). Each trial cycles through complete independent sets of A, B and C totaling at least 128 MiB. The set count is the ceiling of 128 MiB divided by the combined size of A, B and C, clamped to 3–1024. Every set receives the full correctness check. The timer includes iteration through the set pointers and all multiplications, with allocation and validation outside the timed interval. Rotation changes the data between calls without explicitly flushing the cache. The `compact` control revisits all eight layouts from the [November KleidiAI field](../../docs/audits/2026-11-25-ranking/m5-kleidiai-field/README.md) and the squares from 16 to 128 in steps of 16.

The last two panels are separate external controls added after kernel development. They use the logical M, N and K dimensions of every untransposed product within the existing 65,536 per-axis harness limit in [DeepBench’s inference lists](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/gemm_problems.h#L164-L257), in source order. The device panel has all 13 shapes. The server panel has 69 of 75. The other six have K = 500,000. The lists overlap, so report them separately. Only the dimensions come from DeepBench. Both use the same local warm row-major FP32 measurement as the ranking panels.

To check the six longer server products for accuracy separately, use the following command. The comparison uses signed data and a blocked FP64 reference. Allow at least 3 GiB of available memory.

```sh
python3 build/measurements/protocol/stress.py --server-depths build/field > build/measurements/depths.csv
```

## Replay without a Mac

Use Python 3.9 or later. Each replay validates ordering, seed, batch sizes, CPU time, errors and completeness before calculating any score. When replaying archived results without a local `protocol` directory, use the scorer at the measured revision.

```sh
python3 tools/apple-rank/test_score.py
for panel in public unseen edges rotating large compact device server; do
    python3 build/measurements/protocol/score.py "$panel" build/measurements
    python3 build/measurements/protocol/sensitivity.py "$panel" build/measurements
done
```

For each shape, take the median of the paired rival time divided by the COB time for each rival. Use the smallest of these fourteen medians as the shape score. A score of 1.20 means 20% higher throughput. The main score gives every shape equal weight in the geometric mean. The total-time ratio divides the sum of the fastest median rival times by the sum of COB's median times. The old COB revision is scored separately and is excluded from the fourteen rivals.

The stability report repeats the comparison on the first and last pairs of seeds. It checks the median of paired ratios against the ratio of medians. Within each shape it also holds the leading rival fixed and reports how often COB won the 64 pairs, the coefficient of variation and a 95% percentile interval from 4,000 resamples of the pairs. For multi-shape panels it reports a separate interval from 10,000 resamples of the shapes. It uses a two-sided exact sign test with ties omitted. These are sensitivity checks. Related shapes, repeated timings on one machine and selecting the strongest rival limit the statistical interpretation.

## Field and controls

- `cob` and `base` call the public API from separate builds. Both use `COB_STRASSEN_SME=ON`.
- `maxmul` runs MaxMulSK v5.1. Only the public dimensions come from its published experiment. Every timing is measured locally.
- `mp` calls MpGEMM in row-major order. `mpcol` interprets the same buffers as column-major Cᵀ = Bᵀ Aᵀ. Its timed call clears C because this entry point accumulates. The build uses the upstream assembly intact, compiles the original C dispatcher for Apple cores with general registers only, and [preserves d8–d15](peers.cpp) in the adapter once per call. The [build check](check_mp.py) verifies the emitted instructions.
- `apple` uses Accelerate's single-threaded CBLAS. `vdsp` uses [vDSP_mmul](https://developer.apple.com/documentation/accelerate/vdsp_mmul). `eigen` uses a row-major Eigen product with parallelism disabled. `fixed` and `elastic` use the repository's existing one-worker KleidiAI adapters.
- `openblas` uses the pinned upstream SME2 implementation. `brew` uses the installed 0.3.34 build. `blis` uses the m4sme_p configuration with threading disabled. `ulm` is ulmBLAS with one thread.
- `xsmm` uses LIBXSMM 2.1.0 with public JIT dispatch inside each call. `cached` keeps the last generated function pointer. Neither retains data. Both run after code generation. The harness checks the generated kernel's shape, strides, precision, overwrite flag and non-reference status, and records the code size in bytes. The harness reserves a 512 MiB main stack for every method because LIBXSMM uses stack space for transposes. COB itself also runs the small-stack checks.

These are fourteen configurations from nine projects. Both LIBXSMM variants, the column-major adapter and vDSP were added before confirmation. The score report also shows the original ten-rival result.

Before timing each method the harness fills its output with NaNs. The harness checks every element against binary64 DGEMM, both inputs and allocation boundaries. It records maximum absolute error and root-mean-square error across the output cells and all copies for each seed. Each timed batch checks the middle element and output guards. The process-to-caller CPU time ratio must be within 2% of one per method and shape. This is a check for additional CPU workers. It cannot guarantee constant frequency or pin the caller to a particular core.

The separate `guards` executable places inaccessible pages immediately before or after each row. It also checks three products on a caller with a 64 KiB stack. The `retry` executable injects a failed workspace allocation into an isolated copy of the streaming leaf and checks the one-level fallback against an identity product. The `stress.py` run compares old and new COB on positive, sign-paired, shifted, periodic and other correlated inputs. Its results are excluded from the speed ranking. The absolute error limit of 0.002 applies only to the tested distributions. Arbitrary FP32 matrices can exceed it.
