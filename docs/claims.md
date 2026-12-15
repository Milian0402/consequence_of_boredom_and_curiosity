# Performance claims and audit guide

[Project status](project-status.md) · [Verify the archives](#verify-the-archives) · [Test a change](#test-a-change) · [Earlier comparisons](#earlier-comparisons)

## What the evidence supports

**Speed, December 2026.** On one Apple M5 Max, standalone COB at `6617064` led [90 of 90 shapes](audits/2026-12-13-apple/follow-up.md) in each of four warm single-thread runs. Geometric mean throughput was **1.154×** the fastest of 14 rival configurations per shape. All dimensions were known during tuning. Four margins were below 1%. On [481 other sizes](audits/2026-12-13-apple/follow-up.md#testing-new-dimensions) absent from the recorded development runs, the same build led 427 against a smaller field of two or six rivals per size.

**Accuracy, December 2026.** The timed build met the 0.002 absolute error cutoff on the ranked inputs but failed [separate cancellation tests](audits/2026-12-13-apple/follow-up.md#accuracy-outside-the-ranking). The later build, `29b200a`, passed all [23 numerical test runs](audits/2026-12-13-apple/release/accuracy.md), including the expanded cancellation tests. They checked all entries on 775,332 products and selected entries plus finiteness throughout on another 312,634. Two separate rounding examples exceeded 0.002 even with the closest possible FP32 answer.

**The speed ranking belongs to `6617064`.** Applying it to `29b200a` requires new timings. These results establish wins for specific inputs and hardware. They leave open how COB ranks on other CPUs, dimensions, strides and input distributions.

## What the Apple ranking measures

- **Operation.** One CPU thread computes row-major FP32 `C = A × B` with no transposes, `alpha = 1` and `beta = 0`. The 90 shapes use compact arrays with entries uniform in [−0.5, 0.5). The timer includes the entire call, including any workspace allocation, packing and output writes. Reusing a packed B or both packed operands is a separate workload.
- **Checks.** Before timing each seed, the harness compares every output against FP64 DGEMM. It checks guards and a sample during timed batches. The [protocol and controls](../tools/apple-rank/README.md#field-and-controls) describe thread checks, buffer sharing and call order.
- **Scoring.** Each shape gets 64 paired observations per rival across four seeds. Take the median of rival time divided by COB time, then the smallest of the 14 medians. A value above 1 favors COB. The geometric mean weights each shape equally. [Small margins and uncertainty](audits/2026-12-13-apple/follow-up.md#close-finishes)
- **Hardware.** macOS controls core placement and frequency on this M5 Max with SME2.1. The fastest core tier reported 128 KiB of L1 data cache per core and 16 MiB of L2 per performance cluster. Page size was 16 KiB and cache lines were 128 bytes. Other chips need fresh measurements.

### Which competitors count?

The December 90-shape ranking includes **14 configurations from nine projects**, including both Apple Accelerate paths. The [revision manifest](audits/2026-12-13-apple/next/revisions.txt) and [adapter descriptions](../tools/apple-rank/README.md#field-and-controls) identify the builds.

| Project | Configurations |
|---|---|
| Apple Accelerate | Single-thread CBLAS and vDSP (`vDSP_mmul`) |
| MpGEMM | Row-major and column-major adapter, including output clearing where required |
| OpenBLAS | Upstream and Homebrew |
| KleidiAI | Fixed and elastic one-worker paths |
| LIBXSMM | Dispatch on each call and cached function pointer, both after code generation |
| MaxMulSK, Eigen, BLIS, ulmBLAS | One configuration each |

The earlier **open-source-only** comparisons reported proprietary Accelerate separately. Keep that distinction when discussing those results. Include MIT-licensed MpGEMM in future open-source comparisons and separate FP16, integer and compute-only measurements from one-shot FP32. The [November index](audits/2026-11-25-ranking/README.md) lists the CPU-specific fields, including vendor libraries on Linux.

## Verify the archives

Run these commands from the repository root with Python 3.11 or later. They use the standard library.

```sh
python3 docs/audits/2026-12-13-apple/verify.py
python3 docs/audits/2026-12-13-apple/release/check.py
```

The first checks the archived timing results. The second checks library manifests, summary totals and archived cancellation examples. Both work offline. To repeat the multiplications on compatible Apple hardware, follow the [timing instructions for `6617064`](audits/2026-12-13-apple/follow-up.md#replay-the-measurements) or the [numerical instructions for `29b200a`](audits/2026-12-13-apple/release/RUN.md).

## Test a change

For a new ranking, record the CPU, revision, build flags, workload, input distribution, strides, reuse, timing method and competitor versions. Identify sizes used during tuning. Keep fresh dimensions separate and publish losses alongside wins. Use the [Apple ranking harness](../tools/apple-rank/README.md) for the full December field.

The following workflow isolates local changes. Its grid and paired source comparisons answer different questions from the 14-rival ranking.

### Check the build and identify slow shapes

```sh
make clean
make all
make test
COB_BENCH_ROUTE=1 COB_BENCH_CSV=1 sh tools/bench_grid.sh > /tmp/cob-grid.csv
python3 tools/bench_gap_report.py /tmp/cob-grid.csv
```

If a few peak samples are much faster than the medians, pass `--max-drop-percent 15` to the gap report to exclude unstable rows from the ranking and rerun them separately. For a timestamped bundle of the public COB paths, use the [local audit script](../tools/claim_audit.sh).

```sh
COB_AUDIT_REPEATS=11 COB_AUDIT_COOLDOWN_SEC=60 sh tools/claim_audit.sh
```

By default the script writes hardware context, route-aware CSVs, gap reports, stability warnings and a summary under `/tmp/cob-claim-audit-*`. Reports against external libraries are separate from internal comparisons that include packed B and packed A+B. Set `COB_AUDIT_SUITES`, `COB_AUDIT_OUT_DIR`, `COB_AUDIT_SANITY_DROP` or suite-specific shape lists to narrow the run.

### Compare two versions

Use the [paired A/B harness](../tools/paired_ab_bench.sh) with a separate baseline checkout. Replace the first source path and example shape as needed.

```sh
COB_AB_REPEATS=61 COB_AB_MAX_REPEATS=101 COB_AB_CV_TARGET=2 \
  sh tools/paired_ab_bench.sh ../baseline/src/gemm.c src/gemm.c 512x1280x1536
```

The script compiles both translation units with renamed symbols and the same public headers. Check that the flags and linked sources cover the kernel under test. It defaults to one-shot calls. Use `COB_AB_MODE=packed` for packed B or `COB_AB_MODE=packed-AB` for both operands. Set `COB_AB_ITERS` for short samples.

Confirm the paired median, bootstrap interval, sign test and split-half holdout agree before accepting a speedup. Repeat small changes from a cold start when individual timings vary widely. A peak number alone is insufficient. For a direct Accelerate comparison and profiling instructions, see the [benchmark guide](benchmarking.md).

<details>
<summary>Optional MpGEMM calibration and M5 Max counters</summary>

To compare MpGEMM's stock skinny FP32 shapes in a separate checkout, set its directory and use the [calibration script](../tools/mpgemm_calibration.sh).

```sh
COB_MPGEMM_DIR=../mpgemm sh tools/mpgemm_calibration.sh
```

The script records the commit and license scan, runs the stock FP32 benchmark when enabled and writes matching COB route CSVs, `mpgemm-row-sgemm.gaps.csv` and `mpgemm-row-sgemm.all.csv`.

Before adding more shape-specific rules, profile the remaining gaps. On the measured M5 Max, `mperf-stat` used the `as5` KPEP database.

```sh
sudo env MPERF_KPEP_DB=as5 COB_COUNTER_ONLY=one-shot sh tools/counter_probe.sh 64x4096x7168
sudo env MPERF_KPEP_DB=as5 COB_COUNTER_ONLY=packed sh tools/counter_probe.sh 512x1280x1536
```

The helper isolates the implementation using `COB_BENCH_ONLY`. Select `COB_COUNTER_PROFILE=pipeline`, `sme` or `memory` for compatible event groups. On short runs, set `COB_COUNTER_REPEATS=101` or higher to reduce the effect of process setup. Without root access use Xcode's `xctrace` CPU Counters and summarize exported `MetricTable` XML with [the summarizer](../tools/xctrace_metric_summary.py). These ratios describe the CPU pipeline. They cannot measure AMX or SME utilization directly.

</details>

### Recheck correctness and build output

```sh
make test
make all
git diff --check
```

## Earlier comparisons

### November 2026

- [Checked INT8](audits/2026-11-26-certified-inputs/README.md) applies to FP32 inputs that pass integer range and exactness checks. The fresh 3,584-square case beat the fastest tested ordinary FP32 method on Intel and Arm. Dedicated integer and binary methods were compared separately.
- On M5 Max the [ragged HK15 fix](audits/2026-11-25-ranking/hk15-stability/README.md) produced every exact answer on 44 scale-stress matrices. Relative to the original opt-in it reached 1.20–1.30× throughput on eight biased-input comparisons and 0.916× across four ordinary signed layouts.
- In the [Linux comparison](audits/2026-11-25-ranking/leaf-confirmation/README.md), the original standalone ragged HK15 build reached 0.989× the fastest competing method across three fresh Neoverse N2 shapes and 0.799× on the same three Xeon 6975P-C shapes. A vendor-backed COB build led two fresh Arm shapes.

### May to July 2026

The July re-audit overturned the broader May claim. OpenBLAS won at 64³, Accelerate won several layouts and MpGEMM led on multiple stock shapes with 64 rows. The MpGEMM margins were noisy. The [December comparison](audits/2026-12-13-apple/follow-up.md) used a different field and harness.

<details>
<summary>Historical Apple comparisons and sample counts</summary>

- The [July 12 square crossover](audits/2026-07-12-square-crossover.md) measured 1,769 GF/s for COB, 1,642 for MpGEMM, 1,549 for Accelerate and 894 for OpenBLAS at 5,632 square on the M5 Max. MpGEMM ran in an isolated process. On July 13, fused Strassen recombination improved this COB route by a paired median of 1.0495× (95% bootstrap interval 1.0414–1.0988×, 46 wins in 61 pairs, bit-identical output). The July 12 table predates that change.
- On May 27 a paired Accelerate rerun put `512×1216×3072` at parity and left `2048×512×4096` as a target. The [tuning history](project-status.md#may-to-july-2026) covers subsequent route changes.
- The [May 10 audit](audits/2026-05-10-claim-audit.md) recorded a clean build, 127 shape checks and square, medium and skinny suites. A later Apple suite counted 648 checks after a hardcoded count of 645 missed three. The [November validation](audits/2026-11-25-general-gemm.md) covered 667 shapes per configuration.
- The May 6 comparisons used seven repeats for OpenBLAS and BLIS and three for BLASFEO. Focused 31-repeat runs cleared several apparent losses. At 384 square, packed-B COB reached 1,729.78 GF/s against OpenBLAS at 1,620.70. The BLIS reruns covered `512×1280×4096`, `1536×1536×1536` and `1024×1216×1536`. BLASFEO trailed on the sampled one-shot and packed-B paths.
- At `c6108dd` the three-repeat packed-A+B refresh showed no losses to OpenBLAS or BLASFEO. A 31-repeat follow-up at `768×1152×1536` measured a median 1,920.78 GF/s for COB and 1,585.71 for BLIS.
- Earlier samples also covered Rust `matrixmultiply`, `coral-aarch64`, KleidiAI and `tract-linalg`. The KleidiAI compute-only mode excluded packing and was scored separately. The tract packed-both result motivated COB's public packed-A+B interface. After changing traversal order, COB's best of 31 reached 2,013.27 GF/s at 192 square and 2,035.53 at 1,024 square. The same-session tract rerun reached 2,006.11 and 2,026.33 respectively. These were peak figures.

The [optimization timeline](optimization-timeline.md) records individual experiments. The old temporary output directories were local to the test machine.

</details>
