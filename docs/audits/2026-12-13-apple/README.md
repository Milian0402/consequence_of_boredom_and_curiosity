# One-thread FP32 matrix multiplication on Apple M5 Max

**[Numerical checks on `29b200a`](release/accuracy.md)** · The current build passed all 23 suites. [Replay the data or run the tests](release/RUN.md).

**[December 14 follow-up](follow-up.md)** · The newer build led all 90 shapes on all four seeds. This page preserves the initial results and the accuracy issues that prompted the changes.

## Initial comparison

On the [35 published MaxMulSK shapes](https://github.com/UlasSertan/MaxMulSK/tree/7473af234eeaa79061bcc693acca77ad8a4e9c75#results), **COB led all 35 in each of four runs**. Its geometric mean throughput was **1.198×** that of the fastest of 14 rival configurations on each shape. The previous COB led 10 of 35 on the pooled measurements and scored 0.973×. Paired directly, the new code was 1.233× as fast as the old code.

These are sustained, warm measurements on one machine. The test times one complete call from ordinary row-major FP32 inputs to an overwritten FP32 output. Each call does its own packing. The results describe these workloads and these competitors. Several margins are small, and a different problem, precision or processor can change the ranking.

![Each point is a matrix shape. New COB is above the fastest rival on all 35. Earlier COB is above on ten.](../../figures/apple-single-thread.svg)

## The three ranking panels

| Panel | Shapes | Previous leads | New leads | New vs best rival | New vs previous | Sum of median times, best rival / COB |
|---|---:|---:|---:|---:|---:|---:|
| [Public sizes](rank/public.csv) | 35 | 10 | 35 | 1.198× | 1.233× | 1.119× |
| [New sizes](rank/unseen.csv) | 35 | 3 | 33 | 1.124× | 1.265× | 1.086× |
| [Uneven sizes](rank/edges.csv) | 20 | 0 | 14 | 1.059× | 1.876× | 1.037× |
| **All three** | **90** | **13** | **82** | **1.137×** | **1.367×** | **1.103×** |

All 90 shapes are distinct. Across the 55 confirmation sizes, COB led 47 and delivered 1.100× the throughput of the best rival per shape. Across all 90, COB beat the previous version 88 times, with both losses below 1%. It beat each of the 14 rivals on at least 85 shapes. Using one library for the whole suite, the closest challenger was upstream OpenBLAS at 1.186× in COB's favor. With one multiply per shape, COB took 1.909 seconds and the sum of the fastest rival medians was 2.105 seconds.

The 90-shape summary gives equal weight to all shapes. Each of the four runs scored between 1.129× and 1.141×. COB led 80 shapes in every run and 82 in both pairs of runs. A ratio of median times gave 84 leads and 1.138×. The per-shape score uses the median of paired ratios throughout.

### Sensitivity to time spent off the CPU

Using the calling thread’s CPU time for the same paired comparisons gave **1.13772×**, versus **1.13726×** by elapsed time. All 90 win or loss decisions stayed the same. Across the 92,160 timed batches in those panels, caller CPU time summed to 99.16% of elapsed time. For 985 batches it fell below 90%. Every batch remains in both estimates.

[The clock comparison](timing.py) helps separate pauses from execution time. Both clocks are sensitive to processor speed, memory contention and core choice. Elapsed time determines the ranking.

## What changed

- **Packing.** A tile that multiplies one part of B also copies a different part of B to the next buffer. For tall products, tiles can instead transpose the next rows of A. Both jobs run on the calling thread.
- **Large matrices.** The inner Strassen level adds and subtracts operands during packing. It writes the first four products into the output quadrants, then combines them in an order that avoids a known cancellation. The largest balanced products can use 49 smaller multiplies in one streaming region.
- **Small matrices.** The library can transpose in registers, split the reduction over several accumulator tiles or use a small NEON kernel to avoid entering streaming mode. Dedicated paths handle a single row or column.
- **Numerics.** For long reductions a small sample checks alignment between rows and columns, variation in magnitude and sparsity. Depending on the result, the library can skip Strassen, shorten the FP32 sums, accumulate partial sums in FP64 or use native FP64 arithmetic. The public data format stays FP32.

[Dispatch and workspace sizes](../../kernels.md) · [Streaming tiles](../../../src/cob_sme_pipeline.inc) · [Strassen](../../../src/cob_sme_strassen.inc) · [Input checks](../../../src/gemm.c) · [Optimization history](../../optimization-timeline.md)

## Public shapes

| Family | Shapes | Previous COB vs best | New COB vs best | Smallest new lead |
|---|---:|---:|---:|---:|
| Square | 5 | 0.995× | 1.059× | 1.8% |
| Long reduction | 6 | 1.002× | 1.217× | 13.7% |
| DeepSeek, 64 rows | 6 | 0.942× | 1.427× | 25.4% |
| DeepSeek, 128 rows | 6 | 0.935× | 1.301× | 15.3% |
| DeepSeek, 4,096 rows | 6 | 0.990× | 1.075× | 2.1% |
| LLaMA | 6 | 0.977× | 1.129× | 11.3% |

The largest gains were on wide outputs with 64 or 128 rows. For example, 128 × 2,112 × 7,168 fell from 3.015 to 2.064 ms. The fastest rival there, OpenBLAS, took 2.383 ms. On the 4,096 square, COB took 68.42 ms and MaxMulSK took 73.37 ms.

Three leads were below 3%. The 512 square led MpGEMM by 1.76% and won 46 of 64 paired timings. The 1,024 square led MaxMulSK by 2.22% and won 49 pairs. The 4,096 × 32,768 × 512 case led MaxMulSK by 2.09% and won 54 pairs. Treat these as close contests. Across all shapes, 30 leads exceeded 5%.

The best paired rival was MaxMulSK on 27 shapes, OpenBLAS on six, and MpGEMM and Eigen on one each. Against the same competitor on every shape, COB reached 1.225× MaxMulSK, 1.295× upstream OpenBLAS, 1.362× row-major MpGEMM, 1.472× Eigen and 1.686× single-threaded Accelerate CBLAS. The 14 entries represent nine projects. Some are alternative APIs or build configurations of the same library.

[All 35 shapes and individual competitor times](rank/public.csv) · [Paired wins, variation and intervals](rank/public-stability.csv) · [Build revisions](rank/revisions.txt)

### How to read the score

Within each shape we pair the rival time with the COB time for the same seed and round. The median of those 64 ratios estimates relative throughput. We take the smallest of the 14 rival ratios on that shape and the geometric mean across shapes. A score of 1.20× means 20% higher throughput. The same calculation scores old COB separately. Timings in the CSV are microseconds per multiply, with M, N and K in that order. A median of ratios can differ from a ratio of medians.

- With equal weight per shape, the four runs scored 1.1951×, 1.1948×, 1.2030× and 1.1987×. The first pair scored 1.1954× and the last pair 1.2036×. Using ratios of medians gave 1.1974×.
- With one multiply of each shape, the sum of median times was 1.153 seconds for COB and 1.290 seconds for the fastest rival medians, a ratio of 1.119×. This weights expensive products more heavily.
- A 95% bootstrap interval resampling shapes was 1.153–1.246×. The paired median intervals with the leading rival fixed were above one on all 35 shapes. Within-shape paired variation exceeded 2% on 32 shapes. Repeated timings on one host, related shapes and selecting rivals from the data limit the interpretation of these intervals.

## Confirmation on new shapes

On the separate [35 confirmation shapes](rank/unseen.csv), COB led **33 of 35** against the same 14 rivals. The earlier version led three. The new implementation was faster than the earlier one on every shape, with a geometric mean gain of 26.5%. On 48 × 16,128 × 1,280, for example, median time fell from 3.93 to 1.26 ms.

- The paired score was **1.124×** the fastest rival per shape. It was 1.122× in the first two runs and 1.126× in the last two. The 95% interval resampling shapes was 1.090–1.162×. The four individual runs led on 32, 34, 34 and 33 shapes. The sum of median times was 626 ms for COB and 680 ms for the fastest rival medians.
- At **112 × 448 × 24,448**, OpenBLAS took 1.510 ms and COB took 1.613 ms. COB delivered 93.8% of its throughput and trailed on all four seeds.
- At **112 × 704 × 9,024**, COB scored 0.998× against OpenBLAS. The [paired interval](rank/unseen-stability.csv) was 0.990–1.014×. The ratio of median times favored COB. This is a tie for practical purposes and counts as a loss in the reported 33 of 35.

### Uneven sizes

On [20 deliberately uneven shapes](rank/edges.csv), the new code led 14, compared with zero for the previous version. The geometric mean score of 1.059× had a 95% resampled shape interval of 1.025–1.098×. The two-sided sign test across these 20 shapes gave p = 0.115. The size of the improvements is clearer than their frequency on this small panel.

| M × N × K | Leading rival | COB throughput / rival | COB throughput / previous |
|---|---|---:|---:|
| 9,147 × 381 × 2,173 | LIBXSMM | 0.943× | 0.991× |
| 37 × 2,323 × 285 | OpenBLAS | 0.969× | 7.260× |
| 65 × 487 × 12,347 | MaxMulSK | 0.990× | 0.997× |
| 61 × 3,451 × 623 | MpGEMM | 0.992× | 4.804× |
| 2,583 square | OpenBLAS | 0.994× | 1.088× |
| 17 × 1,117 × 219 | Accelerate | 0.9997× | 8.694× |

These are all six losses. Four were within 1% of the leading rival. The [paired intervals](rank/edges-stability.csv) favored the rival in the first three and included parity in the other three. Even after a large improvement, some products with few rows remain difficult to beat.

## Controls outside the ranking

### Different buffers for consecutive calls

On [nine shapes with rotating inputs](rank/rotating.csv), COB led all nine overall and eight in every run. The score was **1.134×** against the best rival per shape, 1.845× against previous COB and 1.103× by total median time. On 1,024 square the pooled margin was only 1.6% and MaxMulSK led on the last seed. [All four runs and paired intervals](rank/rotating-stability.csv)

Each batch cycled through 3 to 591 independent sets of A, B and C, at least 128 MiB combined. Inputs ranged from −1 to 1, twice the amplitude in the ranking. The largest observed absolute error for COB was 0.000265. The test changes the operands and includes per-call packing. Machine caches remain active.

### 9,344 square

In the [large-square check](rank/large.csv), median time was **717.5 ms** for COB, **775.6 ms** for the prior version, 872.2 ms for MaxMulSK and 880.6 ms for OpenBLAS. The new implementation scored 1.222× against MaxMulSK and 1.076× against the prior version. It won [62 of 64 paired timings](rank/large-stability.csv) against MaxMulSK and 59 against the prior version. This is one shape on which the prior version already led.

By the usual `2 × M × N × K` count, that is **2.274 TFLOP/s** of equivalent throughput. Two Strassen levels reduce the actual number of multiplications. This rate cannot be interpreted as measured hardware operations per second. The largest absolute error for COB was 0.0002241.

### Small squares and short, wide products

COB led [15 of 16 compact cases](rank/compact.csv), up from zero. The geometric mean was 1.107× against the fastest rival per shape and 2.748× against the previous version. The eight wide cases scored 1.053×, including a practical tie at 24 × 1,088 × 280. The eight small squares scored 1.165×.

At 32 square, LIBXSMM with an already generated kernel took 94.5 nanoseconds. COB took 106.8 nanoseconds and lost on three seeds, with a paired score of 0.931×. The LIBXSMM path with dispatch inside each call took 180.9 nanoseconds. Both paths use the original inputs. [Variation and seed splits](rank/compact-stability.csv)

### Inference dimensions

The two inference controls use the untransposed dimensions in [DeepBench](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/gemm_problems.h#L164-L257). Both use the same local warm FP32 protocol as the ranking. The lists overlap.

On [all 13 device cases](rank/device.csv), COB was 1.600× as fast as the prior version, but only **0.924×** as fast as the best rival per shape. It led on five, up from zero. The sum of median times slightly favored COB at 1.010×. None of its leads held in every run. [Device timing stability](rank/device-stability.csv)

- Only seven products had more than one output column. COB led five of them.
- Accelerate CBLAS and vDSP split the six single-column cases three each. COB scored 0.835× across those six. The largest shortfall was at 64 × 1 × 1,216, where it delivered 65.2% of vDSP’s throughput.
- The machine was under heavier load in the later device runs. The caller accounted for 97.82% of elapsed time over all device timings, dropping to 96.02% in the fourth run. Using caller time left the same five pooled leads and a score of 0.924×. This check does not remove contention between applications.

On the [69 server cases](rank/server.csv) within the harness limit, COB led **44 of 69**, up from four. It beat the previous version on 64, averaging 1.338× the throughput. The fastest rival per shape still had a small advantage. COB scored **0.993×** with equal weight per shape and **0.987×** by total time. The caller clock gave the same 44 leads. [Per-seed results and paired intervals](rank/server-stability.csv)

| Server products | COB leads | COB vs fastest rival | COB vs previous |
|---|---:|---:|---:|
| Regular matrices | 38/44 | 1.031× | 1.055× |
| Few rows | 3/4 | 1.050× | 3.379× |
| One column | 3/7 | 0.950× | 1.152× |
| Two or four columns | 0/14 | 0.887× | 2.334× |

The largest gap was at 8,448 × 2 × 2,816. COB took 1.95 ms, down from 3.20 ms. Its paired throughput was 78.1% of OpenBLAS. The regular matrix losses included several products with 6,000 columns, where MaxMulSK still led. Six additional server products have depth 500,000 and were checked for accuracy separately.

## Method and scope

The [protocol and three lists](https://github.com/Milian0402/consequence_of_boredom_and_curiosity/tree/c674894/tools/apple-rank) predate the optimizations. Development used the public shapes. The two confirmation lists stayed out of kernel selection. Three common squares appeared in separate development tests. Excluding them gives 44/52 leads and a 1.103× average. [Overlap checks](follow-up.md#overlap-checks) The measured build is [8dd7d09](https://github.com/Milian0402/consequence_of_boredom_and_curiosity/commit/8dd7d095aba8e04664c9fd8759e6e0b525a4211d), compared with [a13b6bb](https://github.com/Milian0402/consequence_of_boredom_and_curiosity/commit/a13b6bb50545aa37afce30c903b111c7d2b24d71). The COB binaries use the standalone public function. No external BLAS or worker pool is linked into that function.

- [Apple M5 Max](checks/cpu.txt), macOS 27.2.1, Apple clang 21. The caller requests user-initiated QoS. macOS controls placement, frequency and temperature. No temperature gate or timing outlier filter was used.
- Compact, disjoint, untransposed inputs and output, `C = A × B`, alpha one and beta zero. Signed uniform values in [−0.5, 0.5) on the ranking panels. The caller supplies the original buffers. Library initialization, generation of the inputs and verification are outside timing. Two explicit LIBXSMM entries use warmed generated code. No library may retain a packed operand.
- Each method has a full preflight comparison with FP64 DGEMM on every shape and seed. Both input arrays, output overwrite and memory guards are checked. Each timed batch checks an output sample and guards. The process CPU time per method and shape must be within 2% of the caller thread's CPU time. On the public shapes the new COB's largest absolute error was 0.0002791, compared with 0.0001051 for the prior code. All methods met the 0.002 limit.
- Each seed uses 16 rounds. The ordering balances position and immediate predecessors within a shape. Two runs traverse each list in reverse. Nothing is selected separately per timing round. The local timing and temperature conditions differ from the original MaxMulSK study.

[Measurement code and controls](../../../tools/apple-rank/README.md) · [Exact scoring](../../../tools/apple-rank/score.py) · [Sensitivity analysis](../../../tools/apple-rank/sensitivity.py) · [COB dependencies](checks/dependencies.txt)

## Accuracy and memory

The 0.002 limit is an empirical test on the inputs here. The sample-based choice of summation order cannot guarantee it for arbitrary FP32 matrices. Opposite signs, different magnitudes or strong correlations can change rounding or trigger slower paths.

- On [95 positive, correlated and cancelling cases](checks/stress.csv), all 267,950,253 new outputs met the limit. The largest error was 0.0012002. The previous version missed it on 63 cases and 78,977,140 values, with maximum error 0.9921875.
- On the [six 500,000-term inference products](checks/depths.csv), all 10,752 new outputs passed. The previous version missed 211 cells across four shapes. These are accuracy controls outside the timing harness's size limit.
- [Guard pages](rank/guards.txt) check 322 cases, with three more on a 64 KiB caller stack. At 6,656 square, [rejecting the larger allocation](rank/retry.txt) forced the one-level retry. It reproduced every one of the 44,302,336 expected values.
- At 4,096 square, temporary workspace fell from 28 MiB to 20 MiB. At 9,344 square, two levels raise it from 105.5 MiB to 277.1 MiB. A one-level retry there takes 49.0 MiB. The input and output buffers are additional.

### What the original stress test missed

A later [775-case test](../../../tools/apple-pairs/rounding.py) repeats the same dot product across a full output. The reference multiplies the FP32 operands in binary64, then uses Python’s `math.fsum` to sum them. [24 cases](checks/rounding-initial.csv) exceeded 0.002 in the first optimized build, compared with 216 for the earlier version. The worst error was 0.078125. Failures occurred on nearly constant products, alternating signs and inputs whose large entries occur at different depth positions.

For example, set every row of A to 1,280 ones followed by 1,280 zeros and every column of B to 1,280 copies of 2⁻¹⁵ followed by 1,280 ones. The dot is exactly 0.0390625. Some entries of the 2,560 square came back as −0.0078125. A small full-dot cosine can hide rounding in large terms that later cancel.

[Injected allocation failures](checks/fault-initial.txt) also showed that rejecting workspace for a guarded calculation could send it back into the ordinary path. The [compact guard-page test](../../../tools/apple-pairs/bounds.c) passed [8,388 products](checks/bounds-initial.txt) on a 64 KiB stack.

### Rounding correction

[The correction](https://github.com/Milian0402/consequence_of_boredom_and_curiosity/commit/eb6be261b43a35fc134d825bfbeafcb5127b8dd0) checks how much the magnitudes overlap and whether large partial sums have opposite signs. It starts checking shorter products and keeps the wider sum when multiple patterns coexist. If workspace is unavailable during a guarded calculation, it can start over with 64 double-precision accumulators on the stack.

This revision, labelled `guard49`, passed [all 775 cases](checks/rounding-fix.csv), with a maximum absolute error of 0.001458 or less. It passed [all five allocation controls](checks/fault-fix.txt), including one that rejects the third request after a partial result has been stored. These checks cover known counterexamples. Sampling can still miss a problematic part of a matrix. The timings above remain those of the initial build.

## Additional accuracy checks on the follow-up build

Build `6617064` passed **326,807** checks in the six suites below. The largest observed absolute error was 0.00198871. These are counts of test products. Several suites repeat controls, and a single failing product can have many bad entries. Each earlier column uses the revision relevant to that test.

| Suite | Products | Earlier revision | Earlier failures | Follow-up failures | Largest follow-up error |
|---|---:|---|---:|---:|---:|
| [Rounding](checks/rounding-next.csv) | 775 | `8dd7d09` | 24 | 0 | 0.000975 |
| [Pulses, isolated values and short reductions](checks/patterns.csv.gz) | 70,646 | `eb6be26` | 1,340 | 0 | 0.001989 |
| [One unusual row and column](checks/outliers.csv.gz) | 57,122 | `6721a7c` | 21,529 | 0 | 0.001954 |
| [Dense shifted and correlated inputs](checks/dense.csv.gz) | 980 | `6721a7c` | 1 | 0 | 0.001954 |
| [Paired vectors](checks/correlated.csv.gz) | 18,216 | `6721a7c` | 4,223 | 0 | 0.001951 |
| [Cancellation](checks/cancellation.csv.gz) | 179,068 | `4f331ea` | 2,376 | 0 | 0.001953 |

The first five suites compare all output values. The cancellation suite compares deliberately difficult dot products, their reflections and the two corresponding diagonal values in symmetric products. It scans the remaining entries for nonfinite values. These tests helped choose the input checks. Their coverage is empirical. An unseen pattern can still evade sampling, and rounding to FP32 alone can exceed 0.002 for large enough answers.

The separate [95 stress products](checks/stress-next.csv) passed on all 267,950,253 output cells. The largest absolute error was below 0.001193. [Six cases with K = 500,000](checks/depths-next.csv) also passed. All [29 allocation controls](checks/fault-next.txt) and [10,420 compact guard products](checks/bounds-next.txt) passed. The [build checks](checks/tests-next.txt) include 909 Apple pipeline cases, the portable build, sanitizers, Release and Debug. The default Make build and the pinned comparison had identical object files for both the dispatcher and the SME kernels. The [standalone library](checks/dependencies-next.txt) links only to libSystem.

The [fixture instructions](../../../tools/apple-pairs/README.md#rounding-and-allocation-failures) describe how to regenerate the inputs. The follow-up rounding table uses the label `v250` for `6617064`. The table of pulses also includes the starting revision (27,193 failures) and the first measured build (3,310). The [replay](verify.py) checks each stored result and pass flag against the 0.002 limit, and recomputes errors from the recorded values where available.

A [later test with isolated blocks](follow-up.md#accuracy-outside-the-ranking) found 234 failures in 6,426 additional cases on this build. The six passing suites do not guarantee an absolute bound.

### Reference rates for the chip

The [register-only loop](checks/throughput.csv) issued FP32 outer products at a median **2.167 trillion operations/s**. Loading two hot, already packed panels gave 2.110 trillion. The [vector multiply-add loops](checks/lanes.csv) exercised individual instructions and their load costs. Each median uses twelve measurements. These rates provide context for the classical kernel. They exclude the work of accepting and returning ordinary matrices. A Strassen product can exceed the first rate when throughput is expressed as the conventional 2MNK divided by time because it does fewer multiplies.

## Offline replay

From the repository root, run the following with Python 3.9 or later.

```sh
audit=docs/audits/2026-12-13-apple
python3 "$audit/verify.py"
python3 "$audit/timing.py" "$audit/rank" public unseen edges --per-seed
for panel in public unseen edges rotating large compact device server; do
    python3 tools/apple-rank/score.py "$panel" "$audit/rank"
    python3 tools/apple-rank/sensitivity.py "$panel" "$audit/rank"
done
```

[The independent checker](verify.py) uses the standard library. It checks the [file hashes](SHA256SUMS), reconstructs each time ratio from the compressed timing records and checks the published tables, CPU use and errors. The two original scorers also validate the order and batch counts and reproduce the intervals. [The plot script](figure.py) uses Matplotlib.

For new measurements see the [build and run instructions](../../../tools/apple-rank/README.md). The [compiler options](checks/compile.txt), [binary hashes](rank/binaries.sha256), [measurement code hashes](rank/protocol.sha256) [test script](checks/test.sh) and [test results](checks/tests.txt) identify the local setup. The eight measurement lists include controls outside the three ranking panels. Each control is reported separately.
