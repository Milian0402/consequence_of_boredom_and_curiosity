# Single-thread FP32 on Apple M5 Max

The updated COB (`6617064`) led **90/90** sizes against the fastest of 14 rival configurations on each. Its geometric mean throughput was **15.4% higher** than that rival and **39.0% higher** than the project at `a13b6bb`. Both versions ran in the same processes on the same buffers.

![COB led 90 of 90 shapes. The earlier library led 17.](../../figures/apple-single-thread-90.svg)

## The 90 shapes

| Panel | Sizes | Earlier leads | COB leads | COB vs best rival | COB vs earlier | Sum of median times, best rival / COB |
|---|---:|---:|---:|---:|---:|---:|
| [MaxMulSK](next/public.csv) | 35 | 7 | 35 | 1.178× | 1.206× | 1.116× |
| [Additional sizes](next/unseen.csv) | 35 | 9 | 35 | 1.158× | 1.303× | 1.093× |
| [Uneven sizes](next/edges.csv) | 20 | 1 | 20 | 1.106× | 1.996× | 1.062× |
| **All** | 90 | 17 | 90 | 1.154× | 1.390× | 1.105× |

The [first experiment](README.md) recorded 82 leads. It reserved two lists of 55 sizes for confirmation. Three squares also appeared in other development runs. The follow-up targeted the weaknesses it exposed, so the 90 sizes in this table are now development cases. COB led all 90 in each follow-up run. The four geometric means ranged from 1.151× to 1.155×. For one multiply of each shape, the sum of median times was 1.775 seconds for COB and 1.961 seconds for the fastest rival per shape.

On the [35 published shapes](next/public.csv), the best single rival over the whole set was MaxMulSK. COB averaged 1.201× MaxMulSK, 1.254× upstream OpenBLAS, 1.336× MpGEMM and 1.615× Apple Accelerate CBLAS. The full tables report every comparison.

### Close finishes

COB led by more than 1% on 86 sizes, more than 3% on 81, more than 5% on 70 and more than 10% on 50. The five smallest margins are shown below. The times are medians. The margin comes from paired ratios, so dividing the two times can give a slightly different value.

| M × N × K | Closest rival | Rival µs | COB µs | Margin | Paired wins | 95% resampled interval |
|---|---|---:|---:|---:|---:|---:|
| 373 × 373 × 373 | OpenBLAS | 55.81 | 55.57 | +0.49% | 45/64 | 1.0019–1.0066× |
| 512 × 512 × 512 | OpenBLAS | 138.18 | 137.17 | +0.56% | 51/64 | 1.0032–1.0115× |
| 704 × 704 × 704 | OpenBLAS | 333.24 | 329.79 | +0.89% | 57/64 | 1.0075–1.0132× |
| 577 × 577 × 577 | OpenBLAS | 198.46 | 196.57 | +0.97% | 54/64 | 1.0082–1.0119× |
| 1344 × 1344 × 1344 | LIBXSMM cached | 2,352.44 | 2,302.50 | +1.77% | 54/64 | 1.0103–1.0264× |

Using ratios of medians gave 90 leads and 1.154×. Paired speed ratios had a coefficient of variation above 2% on 40 sizes. In the direct comparison with the earlier COB the new version led 89/90. At 4096 square it trailed by 0.17% while beating the closest external rival by 7.5%. [Public stability](next/public-stability.csv) · [Additional sizes](next/unseen-stability.csv) · [Uneven sizes](next/edges-stability.csv)

The paired score was 1.15390× by wall time and 1.15387× by caller CPU time. All 90 decisions matched. Across the 92,160 batches, caller CPU time summed to 99.90% of elapsed time. It fell below 90% in 18 batches. All observations stayed in both comparisons.

### Where the changes helped

The [first December run](rank/unseen.csv) lost both 112-row cases below to OpenBLAS. The earlier times in this table refer to the starting revision (`a13b6bb`) measured in the follow-up. The newer kernel keeps shorter column groups busy during long reductions. It can start packing the next panel of an input while computing the current one. Very short bottom strips use indexed vector products, and a partial final column tile no longer needs to do the work of 64 full columns. [Implementation details](../../kernels.md)

| M × N × K | Earlier µs | COB µs | Closest rival | Rival µs | COB vs rival |
|---|---:|---:|---|---:|---:|
| 128 × 2112 × 7168 | 2,697.55 | 1,921.07 | OpenBLAS | 2,200.54 | 1.143× |
| 112 × 704 × 9024 | 896.11 | 714.26 | OpenBLAS | 815.87 | 1.143× |
| 112 × 448 × 24448 | 1,600.25 | 1,258.71 | OpenBLAS | 1,474.07 | 1.172× |
| 37 × 2323 × 285 | 253.32 | 30.64 | LIBXSMM cached | 32.67 | 1.065× |
| 65 × 487 × 12347 | 731.15 | 601.55 | MaxMulSK | 735.70 | 1.221× |
| 9147 × 381 × 2173 | 8,994.96 | 8,170.90 | xsmm | 8,605.44 | 1.052× |

## Testing new dimensions

The [geometry study](../../../tools/apple-pairs/geometry.md) ran all 492 sizes with four independent input seeds. COB at `6617064` led **438/492**. Of these sizes, 481 had no exact match in the [development logs](#overlap-checks). COB led **427/481**, up from **345/481** with the first December build (`8dd7d09`). It led **418** on all four seeds and **384** by more than 5%. All timed products passed. The largest absolute error for COB was 0.000298.

The two large groups, `fringe` and `blocks`, compare both builds to MaxMulSK and OpenBLAS. The other five add MpGEMM, Apple Accelerate CBLAS, KleidiAI fixed and either cached LIBXSMM (tiny) or Eigen. This test has fewer rivals than the 90-shape ranking. It also gives tiny products 197 of the 481 decisions. The table keeps throughput comparisons within each group.

Only **All leads** includes previously measured dimensions. All other columns exclude them. The **All seeds** column counts leads that held for each of the four seeds. Both relative speed columns use geometric means. Values above one favor the follow-up.

| Group | All leads | Earlier leads | Follow-up leads | All seeds | vs best rival | vs earlier COB | Worst vs rival |
|---|---:|---:|---:|---:|---:|---:|---:|
| [tiny](geometry/tiny.csv) | 195/200 | 133/197 | 192/197 | 190 | 1.878× | 1.646× | 0.535× |
| [thin](geometry/thin.csv) | 55/72 | 43/72 | 55/72 | 52 | 1.344× | 1.256× | 0.666× |
| [fringe](geometry/fringe.csv) | 30/32 | 27/32 | 30/32 | 30 | 1.066× | 1.022× | 0.980× |
| [blocks](geometry/blocks.csv) | 16/16 | 14/14 | 14/14 | 14 | 1.193× | 0.992× | 1.159× |
| [long](geometry/long.csv) | 55/64 | 52/64 | 55/64 | 55 | 1.124× | 1.025× | 0.853× |
| [medium](geometry/medium.csv) | 52/72 | 53/72 | 52/72 | 49 | 1.050× | 1.008× | 0.841× |
| [general](geometry/general.csv) | 35/36 | 23/30 | 29/30 | 28 | 1.132× | 1.023× | 0.915× |

The clearest improvements came on very small products and those with few output rows. The earlier build remained 0.8% faster on the large aligned sizes. The medium group gained 0.8% in throughput but lost one lead. Three examples illustrate the remaining gaps.

| M × N × K | COB | Fastest rival | Rival time |
|---|---:|---|---:|
| 57 × 8 × 12 | 0.218 µs | OpenBLAS | 0.117 µs |
| 1 × 640 × 5248 | 41.60 µs | Accelerate | 28.75 µs |
| 22 × 421 × 28593 | 991.39 µs | MaxMulSK | 846.85 µs |

Of the 54 losses, 19 were to OpenBLAS, 14 to Accelerate, 12 to MaxMulSK, four to cached LIBXSMM, three to MpGEMM and two to Eigen. Using caller CPU time instead of elapsed time changed one decision. On 48 × 1088 × 1664, COB scored 0.9988× by elapsed time and 1.0002× by caller CPU time.

### Following up on the large misses

I forced the classical kernel on 21 large products using the same build as above. This isolates what happens when the output ends between 32-row or 32-column tiles. The previous rule allowed Strassen on those products once their harmonic mean reached 6144.

On all 16 products where that rule applied, the classical kernel was faster. Its geometric mean advantage was **6.0%**. That includes both large misses in the new-dimensions check. The four fully aligned controls still favored Strassen, and one smaller product used the classical kernel either way. The revised dispatch keeps the aligned case.

The [raw development trial](checks/ragged.csv.gz) pairs four rounds on each of two seeds. `v250` is `6617064`. `class` adds an early return of 1 in `cob_sme_ragged_output` when M, N and K each reach 2048. `op` and `maxmul` are OpenBLAS and MaxMulSK. The comparison uses the median paired ratio for each shape. These repeat measurements have no effect on the earlier win counts.

## Vectors, changing inputs and inference

These [separate comparisons](../../../tools/apple-pairs/geometry.md#additional-controls) use the first December build (`8dd7d09`) as the previous version. The lead counts compare each build independently with the fastest external method per shape. The last column compares the two builds directly using the median of paired time ratios, then a geometric mean across shapes.

| Inputs | Leads on `6617064` | Previous leads | Speed vs fastest rival | Speed vs previous |
|---|---:|---:|---:|---:|
| [One to four columns](controls/vectors.csv) | 64/96 | 6/96 | 1.336× | 1.665× |
| [Compact](controls/compact.csv) | 16/16 | 16/16 | 1.106× | 0.998× |
| [9,344 square](controls/large.csv) | 1/1 | 1/1 | 1.217× | 0.993× |
| [Changing buffers](controls/rotating.csv) | 7/9 | 9/9 | 1.095× | 0.959× |
| [Device inference](controls/device.csv) | 12/13 | 3/13 | 1.219× | 1.371× |
| [Server inference](controls/server.csv) | 67/69 | 45/69 | 1.229× | 1.241× |

One of the 96 vector shapes appeared in prior development timings. On the other 95, `6617064` led 63 and averaged 1.334× the fastest rival per shape.

The comparison includes 14 rival configurations except on the largest square, which has six. All 208,128 batches are included. The two changing-buffer losses came on the 512 and 1,024 squares. MaxMulSK led both. On server inference the closest loss was less than 0.1% against MaxMulSK on 6,144 × 6,000 × 2,048. The other loss was against vDSP on 3,072 × 1 × 1,024. The same vector occurs in the device list.

### Half a million terms

[Six more DeepBench products](depths/depths.csv) require K = 500,000, beyond the usual 65,536 cap. Both LIBXSMM modes were omitted after the initial check stalled. The [separate protocol](../../../tools/apple-pairs/geometry.md) retains all 4,704 batches, including [errors above 0.002](depths/depths-errors.csv). COB passed all six with a maximum error below 0.000356 and led four. Eigen led on both single-column products. In this small group the mean speed ratio was **1.822×** against the fastest qualifying rival and **1.427×** against the fastest measured rival regardless of error.

## Accuracy outside the ranking

The largest absolute error for COB across the 90 timed shapes was 0.000280 or less. The [six additional suites](README.md#additional-accuracy-checks-on-the-follow-up-build) covered 326,807 deliberately varied products. In them, build `6617064` stayed below 0.002.

A [seventh suite](../../../tools/apple-pairs/windows.py) exposed a weakness in this build. Take one row and one column whose successive products nearly cancel in blocks. Replace some of the blocks with independent terms or zeros. An input check near the middle can miss the signal at either end. In [6,426 tests](checks/windows-next.csv.gz), **234** exceeded 0.002, including 150 exact Gram products. The largest error was 0.06204 at K = 65,536. The check compares the inserted dot with an accurate sum, plus its mirror and two diagonal entries for a Gram product. It requires finite results throughout. This experiment measures the limits of the input checks. It is separate from the timing comparison.

## What the comparison measures

The newer implementation is `6617064`. Every call starts with two ordinary row-major FP32 arrays and overwrites a third. The same CPU thread examines the inputs, allocates scratch space, packs any tiles it needs and computes the output. The library [links only to libSystem](checks/dependencies-next.txt). It keeps no packed input between calls. The caller requests user-initiated QoS. Placement, other system activity and clock frequency remain under macOS control.

The [original experiment](README.md) measured `8dd7d09` against `a13b6bb` and 14 rivals. It set aside the last two lists for confirmation. The follow-up addresses problems the original tests exposed. All 90 sizes were known at that point. The [separate geometry study](../../../tools/apple-pairs/geometry.md) uses 492 sizes defined before choosing the follow-up kernels. See [overlap checks](#overlap-checks) for matches to prior tests.

The [revisions](next/revisions.txt) and [benchmark files](next/protocol.sha256) for the primary comparison stayed fixed apart from COB. The two benchmark executables have the same [binary checksum](next/binaries.sha256). The previous COB in `next` is the project at `a13b6bb`. The `base` column in the geometry and control tables instead means the first December implementation, `8dd7d09`.

- The default inputs on the 90 shapes are uniform in [−0.5, 0.5). Every method sees the same input and output buffers. For each shape, each of four seeds starts with a full comparison against FP64 DGEMM. The tolerance is 0.002 in maximum absolute error. This limit describes the tested matrices. Larger values and other dot products can exceed it.
- Timed batches include a whole number of products, with a target of four billion multiply-adds and at least one product. There are 16 rounds per seed. The order balances each method’s position and its predecessor. Two seeds reverse the list of shapes.
- For each rival and shape, take the median of 64 paired ratios of rival time to COB time. Use the smallest of the 14 rival medians on that shape. A value of 1.10 means 10% higher throughput. Average across shapes using the geometric mean. The previous COB version has a separate score.
- A lead is any score above one. Very small leads can change on repetition. The paired intervals resample within the recorded rounds, with the leading rival fixed. They do not measure variation across machines or fully capture how choosing the fastest competitor affects uncertainty.
- The [public dimensions](https://github.com/UlasSertan/MaxMulSK/tree/7473af234eeaa79061bcc693acca77ad8a4e9c75#results) come from MaxMulSK. All timings here were collected on this M5 Max. The upstream report used an M4 and a temperature gate. This study measures consecutive calls without cooling pauses or removing timing outliers.

## Overlap checks

Before the new geometry study began, I checked 1,515 local timing logs with explicit dimensions against both sets of confirmation sizes. The [inventory](checks/development-shapes.csv.gz) records one row per distinct M, N and K. The `logs` column counts files before the `6617064` freeze, and `initial_logs` counts those before `8dd7d09`. These counts use file modification times in the build directory. They can identify overlaps in recorded tests but cannot establish that a dimension has never been tried elsewhere.

- Three square sizes in the first confirmation list also appeared in development logs before that build, at 320, 704 and 2688. Removing them leaves **44/52** leads and **1.103×** in the [original experiment](README.md), compared with 47/55 and 1.100× using both full lists.
- Three of the 492 geometry sizes match the original eight lists. A broader check against the development logs finds **11** overlaps in total, including the three. They comprise three tiny products, two large squares and the six squares in `general`. There is also one overlap in the separate 96-product vector control, at 256 × 1 × 512.

## Replay the measurements

From the repository root, the main offline check needs only Python’s standard library. The scorer and the independent checker both work from the compressed timing files.

```sh
audit=docs/audits/2026-12-13-apple
python3 "$audit/verify.py"
python3 tools/apple-pairs/recheck.py "$audit/geometry"
python3 tools/apple-pairs/recheck.py "$audit/controls" --controls
python3 tools/apple-pairs/depths.py "$audit/depths"
python3 "$audit/timing.py" "$audit/next" public unseen edges --per-seed
for panel in public unseen edges; do
    python3 tools/apple-rank/score.py "$panel" "$audit/next"
    python3 tools/apple-rank/sensitivity.py "$panel" "$audit/next"
done
```

To collect new timings on compatible hardware, follow the [build requirements](../../../tools/apple-rank/README.md) and use new directories. Pin both measured revisions from this checkout so that the older revision can use the current replay scripts.

```sh
mkdir -p build
COB_REF=6617064da58119882390895bbe41b74d61c7014a bash tools/apple-rank/build.sh build/followup
COB_REF=8dd7d095aba8e04664c9fd8759e6e0b525a4211d bash tools/apple-rank/build.sh build/initial
bash tools/apple-rank/run.sh build/followup build/next rank
```

Run the [other sizes and controls](../../../tools/apple-pairs/geometry.md), [timing and input checks](../../../tools/apple-pairs/README.md) and [other implementations](../../../tools/apple-extra/README.md) in separate runs. Use `build/followup` as the current field and `build/initial` as the earlier field. Avoid running multiple benchmarks at the same time.
