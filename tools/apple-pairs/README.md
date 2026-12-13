# Longer one-on-one comparisons on Apple Silicon

This is a second experiment using the [same benchmark binary](../apple-rank/bench.cpp). It checks whether the result on the 35 public shapes survives a change in timing order and batch length. It has no effect on the [registered ranking](../apple-rank/protocol.md).

## Design

Run the new COB against each of the 14 configurations, the previous release and a second label for the identical COB function. For each shape, opponent and seed, start a fresh process. Warm the methods and verify all values before measuring four back-to-back segments in ABBA or BAAB order. Reverse the order twice over four seeds. This gives each implementation the same average position within the block. The two labels in the self-comparison call exactly the same code. The spread there gives a sense of measurement noise.

Each segment does the smallest whole number of multiplications reaching 500 billion multiply-adds by the classical count. At two trillion operations per second, that takes half a second. Record all segments including faster ones. The block ratio is the sum of the two opponent times divided by the sum of the two COB times. Take the median of the four block ratios per opponent and shape. Compare with the smallest external ratio per shape and take the geometric mean across shapes. Also show the fraction of leads beyond the largest observed self-comparison deviation in either direction. That cutoff is descriptive, with no claim of statistical significance.

This borrows the paired order in [MaxMulSK's comparison](https://github.com/UlasSertan/MaxMulSK/tree/7473af234eeaa79061bcc693acca77ad8a4e9c75#results). It measures sustained use with no temperature gate, cooling pauses or clock-based exclusions. All inputs are freshly generated for each process, then reused within the block. Keep one benchmark process active at a time.

## Run

Build the [Apple comparison field](../apple-rank/README.md) first. Use a new result directory. Each completed block is written before the next starts. Repeating the same command after an interruption checks the manifest and all existing rows before continuing. A corrupt or partial block stops the run.

```sh
python3 tools/apple-pairs/pairs.py run build/pairs --build build/field
python3 tools/apple-pairs/pairs.py score build/pairs --table build/pairs/scores.csv
```

Scoring uses Python's standard library. The `score` command works with either the original `blocks.csv` or its gzip-compressed copy. The result directory includes the binary checksums, build revisions and the hashes of the runner and shape list.
