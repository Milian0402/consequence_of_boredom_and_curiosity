# Claim Audit

This document defines the claim this repository is allowed to make and the
evidence needed to re-audit it.

## Current Claim Status

On one Apple M5 Max, standalone `6617064` led 90 of 90 shapes in each of four warm single-thread runs. The geometric mean was 1.154× the best of 14 measured rival configurations per shape, including Accelerate. The ranking uses compact FP32 matrices with entries in [−0.5, 0.5). All 90 sizes were known during development. Four margins were below 1%. Tests on other inputs found absolute errors above 0.002. [Measured scope, accuracy and replay](audits/2026-12-13-apple/follow-up.md)

The checked INT8 results apply to FP32 inputs that pass the integer range and exactness checks. The fresh 3584-square case beat the fastest tested ordinary FP32 method on Intel and Arm. Dedicated integer and binary methods are compared separately. [Results, eligibility and fallback timings](audits/2026-11-26-certified-inputs/README.md)

COB has measured single-threaded FP32 wins on individual Apple, AMD and Arm workloads. Other tested implementations win on other valid inputs. Each performance claim identifies its CPU, build, dimensions, strides, input distribution, timing convention and comparison field. [Earlier results and archived evidence](audits/2026-11-25-ranking/README.md)

On M5 Max, `COB_ENABLE_HK15_RAGGED` produced every exact answer on the 44 scale-stress matrices after the numerical fix. It ran 1.20–1.30× as fast as the original opt-in on eight biased-input comparisons and 0.916× as fast across four ordinary signed layouts. These are comparisons to earlier COB. The reports provide the separate comparisons against independent libraries. [Numerical results and timing controls](audits/2026-11-25-ranking/hk15-stability/README.md)

In the expanded Linux comparison the original standalone ragged HK15 build reached 0.989× of the fastest competing method across three fresh Neoverse N2 shapes and 0.799× across the same three Xeon 6975P-C shapes. A vendor-backed COB build led two fresh Arm shapes. [Seven-layout confirmation and exact-input stress results](audits/2026-11-25-ranking/leaf-confirmation/README.md)

## Contract

- CPU only.
- Single-threaded execution.
- FP32 SGEMM.
- Row-major inputs and output.
- No transposition.
- `C = A * B`, equivalent to `alpha = 1` and `beta = 0`.
- Public one-shot API, public packed-`B` API, and public packed-`A`+`B` API are
  reported separately.

## Audit Hardware

Current local audit context:

- Machine: Apple M5 Max.
- One calling thread. Core placement and frequency remain under macOS control.
- P-cluster L2: 16 MB per `sysctl hw.perflevel0.l2cachesize` (an earlier 8 MB
  note was wrong).
- The fastest CPU tier reports 128 KiB of L1 data cache per core (`hw.perflevel0.l1dcachesize`).
- Page size: 16 KB.
- Cache line: 128 B.
- SME2.1 is available.

Different Apple Silicon generations need fresh measurements. Do not port route
thresholds or blocking constants from another chip without paired validation.

## Tested Baselines

Licensed/open-source baselines tested so far:

- BLIS.
- OpenBLAS.
- BLASFEO.
- Eigen.
- Rust `matrixmultiply`.
- `coral-aarch64`.
- LIBXSMM exact `beta = 0`.
- `tract-linalg` comparable public paths.
- KleidiAI comparable public one-shot path.
- MpGEMM. Its faster FP16 and int8 rows remain outside this FP32 contract.

Tracked separately:

- Apple Accelerate, because it is a proprietary system framework and still wins
  some small or pack-overhead-heavy cases.
- Packages that wrap Accelerate or ship no inspectable source.

## Required Audit Recipe

1. Build from a clean tree:

```sh
make clean
make all
make test
```

2. Run a route-aware grid for the shape family being claimed:

```sh
COB_BENCH_ROUTE=1 COB_BENCH_CSV=1 sh tools/bench_grid.sh > /tmp/cob-grid.csv
python3 tools/bench_gap_report.py /tmp/cob-grid.csv
```

When long sweeps show large best-to-median drops, pass
`--max-drop-percent 15` to `bench_gap_report.py` so unstable rows do not drive
the top-gap ranking.

For a timestamped audit bundle with hardware context, route-aware CSVs, and
gap reports for the public COB paths:

```sh
COB_AUDIT_REPEATS=11 COB_AUDIT_COOLDOWN_SEC=60 sh tools/claim_audit.sh
```

The script writes `context.txt`, per-suite benchmark CSVs, per-suite gap
reports against external baselines, one-shot-vs-best reports that also include
COB packed-B and packed-AB as internal baselines, sanity reports that flag rows
where the median is far below the best sample, and `summary.md` into a
`/tmp/cob-claim-audit-*` directory by default. Use `COB_AUDIT_SUITES`,
`COB_AUDIT_OUT_DIR`, `COB_AUDIT_SANITY_DROP`, and the suite-specific shape
environment variables when a narrower cold rerun is needed. The audit gap
reports use `COB_AUDIT_SANITY_DROP` as their stability filter.

For MpGEMM calibration, use a separate checkout and run:

```sh
COB_MPGEMM_DIR=/private/tmp/mpgemm_latest sh tools/mpgemm_calibration.sh
```

This helper records the MpGEMM commit and license-file scan, runs MpGEMM's
stock FP32 skinny benchmark when enabled, and emits COB route-aware CSVs for the
same stock shapes plus `mpgemm-row-sgemm.gaps.csv` and
`mpgemm-row-sgemm.all.csv` comparison reports.

3. For any candidate source change, use paired A/B:

```sh
COB_AB_REPEATS=61 COB_AB_MAX_REPEATS=101 COB_AB_CV_TARGET=2 \
  sh tools/paired_ab_bench.sh baseline/src/gemm.c src/gemm.c SHAPE...
```

The default mode compares the one-shot API. Use `COB_AB_MODE=packed` for the
public packed-`B` API and `COB_AB_MODE=packed-AB` for the fully prepacked
packed-`A`+`B` API.

4. Accept a performance change only when the median ratio, bootstrap interval,
sign test, and split-half holdout agree. If implementation CV is high but the
paired ratio is tight, prefer the paired ratio but rerun cold for small deltas.

5. For remaining structural gaps, collect counters before adding more exact
   gates. On this M5 Max, the local counter path is `mperf-stat` with the `as5`
   KPEP database:

```sh
sudo env MPERF_KPEP_DB=as5 COB_COUNTER_ONLY=one-shot sh tools/counter_probe.sh 64x4096x7168
sudo env MPERF_KPEP_DB=as5 COB_COUNTER_ONLY=packed sh tools/counter_probe.sh 512x1280x1536
```

The helper uses `COB_BENCH_ONLY` to isolate the measured implementation. Use
`COB_COUNTER_PROFILE=pipeline`, `sme`, or `memory` for compatible event groups;
if noninteractive root access is blocked, use full-Xcode `xctrace` CPU Counters
and summarize the exported `MetricTable` XML with
`tools/xctrace_metric_summary.py`. Treat those ratios as CPU pipeline evidence,
not direct AMX/SME utilization.

On short-running shapes, set `COB_COUNTER_REPEATS=101` or higher so process
setup does not dominate the sampled window.

6. Re-run correctness and build checks:

```sh
make test
make all
git diff --check
```

## Historical Apple evidence

- The July 2026 current-head re-audit supersedes the May claim for current
  publication. It confirmed an OpenBLAS win at `64^3`, found several Accelerate
  wins, and found current MpGEMM ahead on multiple stock `m = 64` rows. The
  MpGEMM margins were noisy and still need isolated-process paired confirmation,
  but they are enough to suspend the broad claim.
- A later July 12 exact-square crossover audit established a narrower win at
  `5632^3` on this M5 Max: COB `1769 GF/s`, current MpGEMM `1642 GF/s`,
  Accelerate `1549 GF/s`, and OpenBLAS `894 GF/s`. The MpGEMM number came from
  an isolated process, so publish this only as a shape- and machine-specific
  result, not a restored broad claim. See
  `docs/audits/2026-07-12-square-crossover.md` for commands and metadata.
- A July 13 fused Strassen recombination improved the same `5632^3` route by
  `1.0495x` paired median (bootstrap95 `[1.0414x, 1.0988x]`, 46/61 wins,
  bit-identical output), so the July 12 COB number understates current head.
  Rerun the square-crossover audit before publishing an updated figure.
- Final scoped audit note: `docs/audits/2026-05-10-claim-audit.md` records a
  clean rebuild, 127-shape correctness pass, and fresh `square`, `medium`, and
  `skinny` route-aware audit bundle at
  `/private/tmp/cob-final-claim-audit-20260510`.
- Recent external baseline audits are listed below with their output
  directories; rerun them before broadening the claim beyond the recorded shape
  suites.
- Correctness suite currently reports 648 GEMM shape checks on Apple Silicon.
  An earlier hardcoded tally printed 645; the count is now computed per
  executed check, which surfaced three previously uncounted shapes.
- The paired A/B harness reports median ratio, mean-log speedup, bootstrap
  confidence interval, sign-test p-value, and split-half holdout.
- Route-aware benchmarking and `tools/bench_heatmap.py` make dispatcher
  boundaries auditable.
- Fresh baseline audits on Apple M5 Max found no route-worthy gaps against
  OpenBLAS, BLIS, or BLASFEO in the square, medium, and skinny routed families.
  OpenBLAS audit output was `/private/tmp/cob-openblas-audit-20260506`
  with repeats=7; a packed-B square `384` short-run blip cleared on repeat=31
  with COB packed-B `1729.78 GF/s` versus OpenBLAS `1620.70 GF/s`.
  BLIS audit output was `/private/tmp/cob-blis-audit-20260506` with repeats=7;
  repeat-31 reruns cleared short-run one-shot blips at `512x1280x4096`,
  `1536x1536x1536`, and `1024x1216x1536`. BLASFEO audit output was
  `/private/tmp/cob-blasfeo-audit-20260506` with repeats=3; BLASFEO was far
  behind in the default square smoke and showed no one-shot or packed-B gaps.
- After the packed-AB API landed, repeat-3 audit refreshes at `c6108dd` found
  no packed-AB gaps against OpenBLAS (`/private/tmp/cob-openblas-packed-ab-audit-20260506`)
  or BLASFEO (`/private/tmp/cob-blasfeo-packed-ab-audit-20260506`). The BLIS
  refresh (`/private/tmp/cob-blis-packed-ab-audit-20260506`) had one noisy
  packed-AB row and several one-shot rows; focused repeat-31 reruns cleared the
  suspects, including `768x1152x1536` packed-AB at `1920.78 GF/s` median versus
  BLIS `1585.71 GF/s`.
- Remaining baseline smokes also support the current claim boundary:
  Rust `matrixmultiply` and `coral-aarch64` square smokes were far behind COB;
  KleidiAI comparable one-shot samples stayed below COB, while its elastic
  compute-only mode remains out of contract because it excludes packing; and
  `tract-linalg` pack-each and packed-B samples stayed below COB. Tract
  `packed-both` reached about `2030 GF/s`, which motivated COB's public
  packed-AB path; after switching full-aligned packed-AB traversal to B-panel
  outer order, COB's repeat-31 packed-AB square smoke reached `2013.27 GF/s`
  best at `192` and `2035.53 GF/s` best at `1024`, while a same-session tract
  rerun measured `2006.11 GF/s` and `2026.33 GF/s` for those packed-both rows.
- Recent structural wins include skinny SME B-reuse generalization,
  `m = 64, k = 512` threshold lowering, B-pack prefetching, packed-B
  large-square blocking, wide `m = 64` K-chunk tuning, and medium SME direct
  routing for selected `n = 1280..1472` shapes, the public packed-AB path,
  m64 direct SME N-chunking for exact `n = 2560, k >= 12288`,
  `n = 3072, k >= 4096`, and `3584 <= n < 4096, k >= 7168`, plus m64 SME
  reuse routing in the `n = 2560..5120` gap band, small-A packed-B B-panel
  traversal for wide skinny packed-B shapes, and one-shot SME source-`B` reuse
  for exact `512x1216x3072` plus the current `k = 4096`,
  `m = 768/1024/1280/1536/2048`, `n = 512/768` route.
- The May 27 proprietary-baseline rerank moved `512x1216x3072` from an
  apparent Accelerate gap to neutral under the paired Accelerate harness. Treat
  `2048x512x4096` as the clearest current Accelerate target, but keep it
  outside the licensed/open-source claim boundary unless a fresh audit changes
  that scope.

## Claim Boundaries

- Say "verified wins on selected routed shapes" and name the hardware, contract,
  shapes, and competitor version.
- Do not say "fastest matrix multiplication software" without the scope above.
- Include MIT-licensed MpGEMM in any future open-source claim audit.
- Do not fold Accelerate into the open-source baseline set.
