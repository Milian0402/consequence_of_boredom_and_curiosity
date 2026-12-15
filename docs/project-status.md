# Project status

Updated December 15, 2026 · [Build and use COB](../README.md) · [Check the results](claims.md#verify-the-archives) · [Kernel design](kernels.md)

COB aims to be the fastest way to multiply two row-major FP32 matrices on one CPU thread. **The most recent accuracy tests and the published speed ranking cover different builds.** A fresh ranking of the accuracy-tested code is still needed.

## Apple M5 Max results, December 2026

| Build | What was tested | Result |
|---|---|---|
| `29b200a` | [23 numerical test runs](audits/2026-12-13-apple/release/accuracy.md) | All checked entries met the 0.002 absolute error cutoff. Every entry was checked on 775,332 products and selected entries on another 312,634. |
| `6617064` | [90 known shapes](audits/2026-12-13-apple/follow-up.md), four warm runs | Led all 90 in each run. Geometric mean throughput was 1.154× the fastest of 14 rival configurations per shape, including Apple Accelerate. |
| `6617064` | [481 sizes absent from the development logs](audits/2026-12-13-apple/follow-up.md#testing-new-dimensions) | Led 427 against two or six rivals per size. Many losses were on medium products or those with few rows. |

The 90-shape ranking times the full one-shot call, including temporary allocation, packing and writing C. It uses compact, signed random matrices. The [first comparison](audits/2026-12-13-apple/README.md) informed tuning on all 90 sizes. Four leads were under 1%. In the same follow-up runs the starting build, `a13b6bb`, led 17 of 90. The geometric mean speedup over that build was 1.390×.

### Where accuracy changed

The timed build passed the ranking checks and [95 stress cases](audits/2026-12-13-apple/checks/stress-next.csv). A [separate test](audits/2026-12-13-apple/follow-up.md#accuracy-outside-the-ranking) found 234 failures in 6,426 products when parts of a long dot product nearly cancelled. On the [expanded set of 36,798 products](audits/2026-12-13-apple/release/accuracy.md#earlier-failures), `6617064` had 1,016 failures and `29b200a` had zero.

The 0.002 cutoff is a test criterion. On other inputs, even the [nearest FP32 answer](audits/2026-12-13-apple/release/accuracy.md#where-rounding-alone-exceeds-the-cutoff) can exceed it. The numerical checks include targeted regressions, so their pass rate cannot predict the error rate on arbitrary inputs.

## Using and comparing COB

- The [public API](../include/cob_gemm.h) supports independent row strides. For repeated products callers can keep a packed B or both packed operands. [Benchmark these modes separately](benchmarking.md).
- [Kernel selection](kernels.md) covers Apple AMX and SME2.1, Arm64 NEON, x86-64 and scalar paths. On Apple Silicon, COB can overlap packing with computation on the same thread and use wider accumulation for difficult reductions. Two levels of Strassen can increase workspace substantially at 9,344 square.
- [Comparison rules and replay](claims.md) explain which libraries ran in each test. The [cross-platform ranking index](audits/2026-11-25-ranking/README.md) separates CPUs, inputs, layouts and third-party BLAS builds. No single implementation led on all tested workloads.

## Earlier work

### November 2026

- The [optional checked INT8 library](checked-int8.md) accepts FP32 arrays containing bounded integers and falls back for other values. On a fresh 3,584-square integer case it reached 2.98× the fastest tested ordinary FP32 method on Intel and 4.81× on Arm. A cropped rectangle measured 0.85× on Intel. [Timings and exclusions](audits/2026-11-26-certified-inputs/README.md)
- The [HK15 stability tests](audits/2026-11-25-ranking/hk15-stability/README.md) matched all 266,354,000 exactly representable outputs on M5 Max. On eight cropped layouts, all 469,839,504 additional outputs met the test tolerance. The fix improved throughput on biased inputs and cost throughput on ordinary signed inputs. Both HK15 options default to off.
- The [general GEMM audit](audits/2026-11-25-general-gemm.md) recorded 667 Apple test shapes in each of three configurations. That count belongs to the November test suite.

### May to July 2026

The July re-audit superseded the broad May claim. OpenBLAS led at 64³, Accelerate led on several layouts and MpGEMM was faster on multiple stock shapes with 64 rows. [Historical comparisons](claims.md#may-to-july-2026) · [Design rules](optimization-design-rules.md) · [Full tuning timeline](optimization-timeline.md)

<details>
<summary>Earlier Apple kernels, measurements and rejected approaches</summary>

These measurements describe the source and hardware used at the time. See the [kernel reference](kernels.md) for current dispatch rules.

**Packing and reuse.** The first optimizations tuned AMX blocking, SME tuple loads, B prefetch and packed A+B traversal. Skinny SME reuse expanded to 64, 96 and 128 rows. Separate changes targeted high K and widths of 2,560–5,120 at 64 rows, medium widths of 1,280–1,472 and packed-B traversal for small A. A 64-row subpanel path reused a strided B slab of 192–512 columns across four groups of 16 rows. The SME capability cache gained thread-safe initialization.

**Medium products.** For M = 512–896, N = 1,024–1,280 and K ≥ 3,072, one-shot SME packing and reuse improved the geometric mean by 1.076× across 12 shapes in 31 repeats. All 12 medians improved. Six representatives beat Accelerate in 184 of 186 pairs. On July 9 a no-copy AMX traversal improved `512×1152×2048` by 1.1613× over the prior source. Accelerate/COB throughput then measured 0.9598×. Five nearby products improved by 1.0864–1.2294×. At `2048×512×4096`, falling back to AMX narrowed Accelerate's lead from 1.1101× to about 1.07×. SME direct won at `512×512×2048` and `512×512×4096`. AMX won over SME reuse at `1536×768×4096` and `2048×768×4096`.

**Strassen.** One level replaced eight half-size products with seven on balanced contiguous problems. In five cooled repeats over six shapes the geometric mean gain was 1.181×, with medians of 1.114–1.233× and maximum absolute errors of 0.00066–0.00105. Thermal noise was substantial, but each bootstrap lower bound exceeded 1.08×. Lowering the square crossover to 5,632 gave a 1.1296× paired median in 15 repeats (95% bootstrap interval 1.0803–1.1813×) and maximum error 0.000667572. The [July 12 comparison](audits/2026-07-12-square-crossover.md) preceded the July 13 fused recombination that cut half-matrix touches from about 32 to 18. The latter produced bit-identical output and a further 1.0495× paired median. Forming packed operands directly with the same three-buffer workspace was neutral at 5,632 square.

**Negative results.** Eleven 16×64 and six 32×32 SME schedules gave no stable gain on the packed-B reuse paths. At 64 rows, no-copy AMX reuse, direct-source SME 32×32 and fused-pack SME 32×32 were slower. On the tested M5, AMX trapped with `SIGILL` while SM and ZA were live or ZA alone remained live. Disabling both states allowed AMX setup and teardown. These results ruled out the tested overlap schedules on that hardware and OS.

**Profiling.** High-K traces concentrated in `cob_sgemm_16x64_sme_from_packed_b64_tuple`. Changes to prefetching, compiler unrolling, A packing, panel traversal, exact chunk sizes and fixed-KC specialization gave noisy, neutral or negative results. The no-copy July 9 change addressed the setup cost that separated one-shot and packed-B performance. CPU counters for `2048×512×4096` showed similar pipeline ratios in COB and Accelerate. A proposed contiguous 64-column public packed-B layout would require a versioned ABI change.

**Comparing MpGEMM.** Interleaving the two libraries in July caused a crash, so the July 12 timing used an isolated process. The [December harness](../tools/apple-rank/README.md#field-and-controls) preserves callee-saved registers and checks the compiled dispatcher before running both libraries in one process.

</details>
