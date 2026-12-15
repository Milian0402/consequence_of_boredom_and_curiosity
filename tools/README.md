# Benchmark tools

For a quick timing, [build and run the benchmark](../README.md#build-and-run). To check a published number without building anything, use the [offline archive commands](../docs/audits/README.md#check-the-saved-results-offline).

## Choose a comparison

| Question | Tool |
|---|---|
| Which shapes are slow on this machine? | [Sweep a grid and inspect the gaps](../docs/benchmarking.md#grid-sweeps) |
| Did my source change help? | [Compare two checkouts in paired runs](../docs/claims.md#compare-two-versions) |
| How does COB compare with a specific BLAS? | [Build the external BLAS benchmark](../docs/benchmarking.md#external-blas-libraries) |
| How was the 90-shape Apple test scored? | [Primary field and controls](apple-rank/README.md) · [Protocol](apple-rank/protocol.md) |
| How do other sizes, repeated calls and more Apple kernels compare? | [Long paired runs](apple-pairs/README.md) · [Fresh sizes](apple-pairs/confirmation.md) · [Additional implementations](apple-extra/README.md) |
| How do I repeat a Linux or cross-platform study? | [Find the measured revision](../docs/audits/2026-11-25-ranking/README.md) · [Build from that revision](world-rank/README.md) |

Each published study records its own inputs, competitor versions and timing rules. The original Linux experiments in [native-gemm](native-gemm/) and the studies in [world-rank](world-rank/) include scripts tied to specific source revisions. Use the revision listed in the relevant report for a historical comparison.

## Check the Apple analysis scripts

From the repository root, run these tests separately from the C library tests. They exercise the benchmark analysis without starting timing runs.

```sh
python3 -B -m unittest discover -s tools/apple-rank
python3 -B -m unittest discover -s tools/apple-pairs
python3 -B -m unittest discover -s tools/apple-extra
```

The [dataset exporter](export_hf_dataset.py) combines the [current timeline](../docs/optimization-timeline.md) and the [historical chapters](../docs/history/README.md) in the original entry order. It also reads local benchmark artifacts. The checked-in dataset and dashboard are snapshots.
