# Longer one-on-one comparisons on Apple Silicon

This is a second experiment using the [same benchmark binary](../apple-rank/bench.cpp). It checks whether the result on the 35 public shapes survives a change in timing order and batch length. It has no effect on the [registered ranking](../apple-rank/protocol.md).

The separate [geometry checks](geometry.md) cover other sizes and DeepBench workloads. The [confirmation tests](confirmation.md) draw sizes from a frozen commit and measure each packed interface separately.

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

## First call

[The first-call test](first.cpp) measures a different cost. Each observation starts in a new process. It loads one library, sets its threading policy, fills fresh matrices, and times exactly one product. It then verifies every element against FP64, both inputs, allocation boundaries and any generated kernel. Library loading, input generation and the reference calculation are outside timing. First-use work done inside the multiply, including LIBXSMM code generation, is charged to that call. Both LIBXSMM variants start without a cached function. Filesystem caches, CPU temperature and frequency remain under system control.

There are 16 distinct seeds, each with a separate process for each of the 16 entries on 35 public shapes. The run balances method positions and immediate predecessors within each shape. Pair times by shape and seed, take the median ratio for each rival, then select the smallest external ratio per shape before calculating the geometric mean. For each method the total process CPU time must be within 2% of the caller CPU time. The same check per shape allows an additional two microseconds per process for the clock reads and resolution. A 256-square product can take only a few tens of microseconds.

Run separately from both other measurements. This creates a separate executable named `first` in the build directory.

```sh
python3 tools/apple-pairs/first.py run build/first-results --build build/field --table build/first-results/scores.csv
python3 tools/apple-pairs/first.py score build/first-results
```

## Larger signed values

[The unit-range comparison](unit.py) uses the same 35 shapes, four seeds, 16 entries, call order and batch counts as the main ranking. It doubles both input arrays to span [−1, 1), close to the [upstream distribution](https://github.com/UlasSertan/MaxMulSK/blob/7473af234eeaa79061bcc693acca77ad8a4e9c75/common/utils.hpp#L13-L20). This quadruples the exact answer. Branches triggered by input values may change.

For this comparison only, collect timings up to a maximum absolute error of 0.008 so that the time for the very same failing call is visible. Apply the original **0.002** limit to every method, including COB, across all seeds of each shape for the eligible comparison. `speed` counts every measured competitor, including any that missed the limit. `eligible_speed` only counts opponents that passed and is empty when COB failed or all external rivals failed. `errors.csv` lists the largest absolute errors before applying either cutoff. A private copy of the runner and scorer performs collection. The primary ranking and its 0.002 cutoff are unchanged.

```sh
python3 tools/apple-pairs/test_unit.py
python3 tools/apple-pairs/unit.py build/unit --build build/field --table
python3 tools/apple-pairs/unit.py build/unit
```

## Repository benchmark inputs

[The native comparison](native.py) uses the same 35 public cases with the [repository benchmark generator](../../bench/bench_gemm.c). Seed zero uses the benchmark's initial state. For three more streams add 17777 times the seed to the dimension expression before the XOR. Fill A first and B second without resetting the generator. Each value is one of 2,001 fractions from −1000/997 through 1000/997. Coincidental equal values can affect the decision to use wider sums.

The four external entries are MaxMulSK, MpGEMM, Apple Accelerate and OpenBLAS. Compare with the prior measured COB build `6617064` in the same process. Each seed has six balanced rounds per shape. As with the doubled-input comparison, stop collection above 0.008 and require at most 0.002 on every seed for a method to qualify on a shape. Keep both rankings available.

```sh
python3 tools/apple-pairs/test_native.py
python3 tools/apple-pairs/native.py build/native --build build/release-field --previous build/followup --table
python3 tools/apple-pairs/native.py build/native
```

## Other input values and row strides

The [input comparison](structured.py) asks how much the result changes when identical dimensions have different data. It also checks separately padded row strides. The [per-shape driver](structured.inc) uses the library loader, guards, clock types, thread policy and CSV header from the original warm benchmark. It checks every output against FP64, all padding and both inputs before timing. Each panel uses a complete balanced order for each of four new seeds, with a target of two billion multiply-adds per batch and at least one product. Values always enter and leave through FP32 buffers.

| Panel | Generation from independent draws in [−1, 1) |
|---|---|
| `signed` | Unchanged |
| `strided` | Same values with 7, 17 and 11 extra floats per row of A, B and C |
| `half` | Round to binary16 then store as FP32 |
| `padded` | Set the last ⌊K/8⌋ entries of each dot to zero in both inputs |
| `positive` | Uniform [0, 1) |
| `relu` | Replace negative values with zero |
| `binary` | Use only the signs, −1 and +1 |
| `q6`, `q7` | Integer multiples of 1/64 or 1/128 in [−1, 1) |
| `offgrid` | As for `q7`, then add 1/256 to the last element of B. The last column of A must include a magnitude of at least 3/4 |
| `gram`, `positivegram` | Set B equal to Aᵀ for signed or positive inputs |
| `almost` | As for `gram`, then change the penultimate element of B by 1/4 toward zero |

Use `--earlier` for the first measured build (`8dd7d09`). `base` still means `a13b6bb` and `initial` means `8dd7d09`. Neither is an external rival. For exact Gram products, [two extra Accelerate controls](syrk.c) know in advance that the matrix is symmetric. These appear separately under `specialized_speed` and `specialized_eligible`. Both pay for copying the lower triangle to the upper one. The double-precision control also pays for allocation and conversion both ways. The strided panel uses only libraries with support for independent row strides in these adapters.

Collect times even for finite outputs that miss the accuracy cutoff, then apply the same 0.002 limit to every method over all four seeds. The table keeps all times and per-method errors. An empty `eligible_speed` means COB failed or no external rival passed. The unfiltered `speed` compares time alone.

```sh
python3 tools/apple-pairs/structured.py build/structured --build build/field --earlier build/initial --table
python3 tools/apple-pairs/structured.py build/structured
```

## Rounding and allocation failures

A separate [accuracy check](rounding.py) repeats a row and a column over a full product. All outputs have a common reference. Each reference multiplication is exact in binary64 and Python's `math.fsum` sums the terms. The minimum and maximum cover every output element. It tests short sums close to a rounding boundary, inputs with little overlap in their nonzero terms, and alternating bands of different signs and magnitudes. NumPy supplies storage and repeatable FP32 inputs.

[The allocation check](fault.c) injects failures at specific workspace requests. It includes a multiply that has already written a partial result and three compact products whose column packing buffer is unavailable. A patch of strongly correlated entries across four adjacent tiles also exercises late failures while repairing an otherwise ordinary result. The public function must recompute the full output, preserve stride padding and meet the same absolute-error limit. A packed-B multiply rejects its first scratch allocation and then all scratch allocations. The next multiply reuses both packed inputs with no scratch. The fault test builds from source and needs an Apple processor with SME2.1.

```sh
python3 tools/apple-pairs/rounding.py build/followup --earlier build/initial > build/rounding.csv
bash tools/apple-pairs/fault.sh . build/test-fault
```

[Additional narrow cases](patterns.py) include pulses, short nonzero prefixes, isolated entries and nearly constant columns on either side of partial-sum boundaries. [Masked cases](isolated.py) also check that the other entries stay zero within the error limit. Each row describes a product. Some controls are repeated. The optional `--corrected` argument adds the revision from the first rounding correction to the comparison. Run from the repository root with a fresh `build/corrected` directory.

```sh
mkdir -p build/corrected
git archive eb6be26 | tar -x -C build/corrected
make -C build/corrected COB_STRASSEN_SME=ON all
cc -dynamiclib build/corrected/build/gemm.o build/corrected/build/strassen_sme_leaf.o -o build/corrected.dylib
python3 tools/apple-pairs/patterns.py build/followup --earlier build/initial \
    --corrected build/corrected.dylib > build/patterns.csv
```

[Outlier cases](outliers.py) replace a single row and column in a signed or ramp product. The replacements include alternating zeros, short periods and long runs surrounded by ordinary values. Each element is checked against one of four independently summed dot products. The comparison build predates the extra check at the ends of each row and column. The separate [rounding bound](chains.py) uses rational arithmetic to add half-ulp bounds over each short dot-product tile and over linear chains with or without a smaller initial segment. It assumes round-to-nearest, input magnitudes at most one, a fused multiply-add for each term and the exact operation order in the kernel.

```sh
mkdir -p build/before
git archive 6721a7c | tar -x -C build/before
make -C build/before COB_STRASSEN_SME=ON all
cc -dynamiclib build/before/build/gemm.o build/before/build/strassen_sme_leaf.o -o build/before.dylib
python3 tools/apple-pairs/outliers.py build/followup --before build/before.dylib > build/outliers.csv
python3 tools/apple-pairs/chains.py
```

[Transition cases](transitions.py) start one dot product with ordinary data, then switch to repeated values or to terms with nearly reciprocal magnitudes. Small errors can build up as the products round in the same direction. Some cases interrupt the pattern, change sign, or end with another ordinary section.

- `tails` checks all outputs of 26,624 products. The inserted vectors include runs, gradual drift and cancellation.
- `linked` checks all outputs of 35,280 products. Each input can have substantial variation even as the magnitude of the product stays almost constant.
- `ties` checks all outputs of 10,800 products with 302 to 768 terms. The additions in an interrupted run can land halfway between consecutive FP32 results. The cases include a single hidden row or column and three different starting points for the ties.
- `staggered` checks all outputs of 30,500 products. One group varies both factors while keeping the products nearly constant except for three interruptions. The other two groups hold one magnitude fixed and vary the other in steps of a power of two. Both constructions vary the rounding offset with the growing sum.
- `scaled` checks all outputs of 8,192 products. The background scale varies independently of the planted signal. Random and periodic interruptions can hide an otherwise strong pair.
- `independent` generates 4,608 products with a separate random background at each entry. It checks the planted dot for accuracy and the entire output for finiteness. Use `--seed` and `--count` with `independent` or `scaled` to draw another set.

Each reference dot uses binary64 products and `math.fsum`. The five exhaustive checks repeat background rows and columns, so four reference dots cover every entry. The optional `--before` argument adds a comparison on the same buffers. Only errors in the new build affect the exit status.

```sh
for suite in tails linked ties staggered scaled independent
do
    python3 tools/apple-pairs/transitions.py build/followup --suite "$suite" \
        --before build/before.dylib > "build/$suite.csv" || exit 1
done
```

[Paired vectors](correlated.py) share signs, short periods or quantized magnitudes. They check both orientations of a hard dot between otherwise ordinary rows and columns. The reference sums products with `math.fsum`.

[Long dense reductions](dense.py) include independently shifted, paired,
correlated and one-sided positive inputs. The 440 varied products are
followed by 540 products with three independent seeds near dispatch
boundaries. Each entry is compared against a single-threaded FP64 reference.
Use the same comparison library as in the outlier tests.

```sh
python3 tools/apple-pairs/correlated.py build/followup --before build/before.dylib > build/correlated.csv
python3 tools/apple-pairs/dense.py build/followup --before build/before.dylib > build/dense.csv
```

[Cancellation cases](cancellation.py) insert two related vectors among independently varying vectors. Many of the more difficult dots have strongly correlated signs for part of a row and opposite signs elsewhere. The check compares the inserted dot against `math.fsum` and scans the whole output for nonfinite values. When B equals A transposed, it also compares the reflected dot and the two corresponding diagonal entries. The reference build here has the fixed-point kernel and predates the sign check and transpose shortcut. The allocation test above also exercises both shortcut paths, including failure to allocate space for a packed panel and for the table of signs.

```sh
mkdir -p build/pre-sign
git archive 4f331ea | tar -x -C build/pre-sign
make -C build/pre-sign COB_STRASSEN_SME=ON all
cc -dynamiclib build/pre-sign/build/gemm.o build/pre-sign/build/strassen_sme_leaf.o -o build/pre-sign.dylib
VECLIB_MAXIMUM_THREADS=1 python3 tools/apple-pairs/cancellation.py build/followup \
    --before build/pre-sign.dylib > build/cancellation.csv
```

[Compact guard pages](bounds.c) check for reads and writes past an array boundary. Each case is placed once at the beginning and once at the end of writable memory. All operands have compact row strides. The packed cases copy each complete packed array into a read-only mapping next to a protected page, then reuse it for both interfaces. The caller runs on a 64 KiB stack.

```sh
cc -std=c11 -O3 -D_DARWIN_C_SOURCE -Iinclude tools/apple-pairs/bounds.c build/followup/cob.dylib -o build/bounds
(cd build/followup && ../bounds)
```

The [isolated block tests](windows.py) keep portions of a pair of strongly related vectors. In each product they check the affected entry against a double-precision sum of exact FP32 products using `math.fsum`. The transpose cases also check the symmetric entry and both modified diagonal entries. The driver checks every output for finiteness. It exits with an error if the requested build exceeds 0.002 in any case. Use a single-threaded NumPy configuration throughout.

| Suite | Structure | Products | Failures on `6617064` |
| --- | --- | ---: | ---: |
| blocks | Prefixes, suffixes and separated blocks | 6,426 | 234 |
| islands | Interior runs, holes and interruptions | 9,660 | 325 |
| skinny | One row or column through the matrix kernel transitions | 7,392 | 236 |
| partial | Reduced amplitudes and shifted runs of varying lengths | 13,320 | 221 |

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for suite in blocks islands skinny partial
do
    python3 tools/apple-pairs/windows.py build/followup --suite "$suite" >"build/$suite.csv"
done
```

## Instruction throughput

Two separate microbenchmarks put the arithmetic rates in context. The first repeats four 16 × 16 FP32 outer products using registers alone or rereading two packed panels. The second runs three forms of FP32 vector multiply-add into ZA, either reusing registers or loading the left operand from a small hot buffer. Neither measures the public API or counts toward a ranking. The programs need the 16-lane streaming vector length used by the Apple kernels.

```sh
for test in throughput lanes; do
    cc -std=c11 -O3 -mcpu=apple-m4 -march=armv8.7-a+sme+sme2 -D_DARWIN_C_SOURCE \
       -Wall -Wextra -Wpedantic "tools/apple-pairs/$test.c" -o "build/$test"
    "build/$test" > "build/$test.csv"
done
```

Each test warms up, varies the order between iterations and checks every output. The CSV includes per-run process, caller and elapsed times. In `throughput.csv` the `panels` flag selects the load loop. In `lanes.csv`, `load` plays the same role and `form` selects four vectors (0), one shared vector (1) or an indexed lane (2). Each rate counts one multiply and one addition for each active lane or outer-product cell.
