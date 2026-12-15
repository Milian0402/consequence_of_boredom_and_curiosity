# Benchmark and accuracy archive

Each report describes the hardware, inputs and revision tested. For the current library, start with [project status](../project-status.md). For new measurements, see the [benchmarking guide](../benchmarking.md).

## Apple M5 Max · December 2026

| Revision | What the tests showed |
| --- | --- |
| `8dd7d09` | The [initial comparison](2026-12-13-apple/README.md) recorded 82 leads across 90 shapes. |
| `6617064` | In the [follow-up](2026-12-13-apple/follow-up.md), COB led all 90 known shapes in each of four warm runs against 14 rival configurations. On [481 additional sizes](2026-12-13-apple/follow-up.md#testing-new-dimensions) with fewer rivals, it led 427. [Cancellation tests](2026-12-13-apple/follow-up.md#accuracy-outside-the-ranking) exposed errors. |
| `29b200a` | COB passed all 23 [numerical suites](2026-12-13-apple/release/accuracy.md), including the earlier cancellation failures. The archive has no equivalent 90-shape timing run for this revision. |

On the [MaxMulSK shapes](https://github.com/UlasSertan/MaxMulSK/tree/7473af234eeaa79061bcc693acca77ad8a4e9c75#results) alone, `6617064` averaged 17.8% higher throughput than the fastest rival per shape. To inspect a timing, open the [35 public shapes](2026-12-13-apple/next/public.csv), [35 additional shapes](2026-12-13-apple/next/unseen.csv) or [20 uneven sizes](2026-12-13-apple/next/edges.csv). The [same directory](2026-12-13-apple/next/) holds the compressed per-seed measurements, revision list and binary hashes. The filename `unseen.csv` comes from the initial comparison. Those sizes were known by the follow-up.

## Earlier studies by question

| Question | Reports |
| --- | --- |
| Which implementations led on each CPU? | [November FP32 rankings](2026-11-25-ranking/README.md) · [Large rectangles across three CPUs](2026-11-25-general-gemm.md) · [Earlier Apple and AMD results](2026-11-25-ranking/earlier/README.md) |
| What changed the Apple results? | [Strassen on SME](2026-11-25-strassen-sme.md) · [Wide matrices](2026-11-25-ranking/m5-wide-release/README.md) · [Changing inputs](2026-11-25-ranking/m5-changing-inputs/README.md) |
| How did the Linux kernels compare? | [Native SIMD](2026-11-25-linux-native.md) · [Arm panels](2026-11-25-ranking/arm-wide-panels/README.md) · [AMD EPYC](2026-11-25-ranking/amd-standalone-wide/README.md) · [Intel memory layouts](2026-11-25-ranking/intel-layout-factors/RESULTS.md) |
| Can lower precision preserve FP32 accuracy? | [FP16 on Apple](2026-11-25-ranking/fp16-components/README.md) · [BF16 on Linux](2026-11-25-ranking/bf16-components/README.md) · [Checked INT8 for bounded integers](2026-11-26-certified-inputs/README.md) |
| Which early claims held up? | [May claim audit](2026-05-10-claim-audit.md) · [July test on the 5632 square](2026-07-12-square-crossover.md) |

## Check the saved results offline

Run any of these commands from the repository root with Python 3.11 or later. They read archived data without building or timing the library.

```sh
# Apple timing tables and recorded errors, including earlier failures
python3 -B docs/audits/2026-12-13-apple/verify.py

# Numerical summaries, library manifests and cancellation records
python3 -B docs/audits/2026-12-13-apple/release/check.py

# Checked integer products on Linux and Apple, plus application records
python3 -B docs/audits/2026-11-26-certified-inputs/verify.py
```

The numerical replay checks the consistency of the saved summaries. To repeat the multiplications, follow the [numerical test instructions](2026-12-13-apple/release/RUN.md).
