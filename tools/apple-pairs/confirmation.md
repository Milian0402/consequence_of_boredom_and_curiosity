# Follow-up speed checks

These comparisons use the [balanced timing harness](../apple-rank/README.md) and its original error and CPU checks. Build the [primary field](../apple-rank/README.md) in `build/before` at `6617064` and in `build/after` at the new revision. Both use the same toolchain. Each run needs a fresh result directory. Pass only the directory name to replay saved results.

## Sizes drawn after freezing the code

The [generator](fresh.py) uses the **full Git commit ID of the new build** as part of the key for every draw. Freeze the source before generating the dimensions. Report all four groups, including any repeats of earlier test sizes. Show any such repeats separately. Keep the results attached to that commit, even if a subsequent change improves one of these sizes.

| Group | 32 products per group | Multiply-adds per batch |
|---|---|---:|
| boundary | 16 squares and 16 nearby rectangles within 15 of multiples of 64 from 256 to 1,088 | 1 billion |
| rectangles | 16 wide and 16 tall products, half with partial output and reduction tiles | 1 billion |
| slim | One to 16 output rows, then four draws each for one to four output columns, interleaved | 64 million |
| short | 16 shallow reductions at K = 1–16 and 16 compact products at K = 17–128 | 64 million |

These targets follow the original minimum of one and cap of 65,536 full products. On each shape, time both COB builds and all 14 original rivals, with no change to the public calls. Use seeds 13271, 28468, 35101 and 47860, reversing the input order for even seeds. Each seed uses one complete cycle with all 16 entries. The score for a shape is the smallest of the 14 median paired rival-to-COB time ratios. The `base` column compares the two COB builds.

```sh
python3 tools/apple-pairs/fresh.py build/fresh --build build/after --previous build/before --table
python3 tools/apple-pairs/fresh.py build/fresh
```

## Narrow and wide outputs

Use a separate draw for the shapes affected by the later dot kernels and the direct reads of B. These 256 cases have four rivals, selected in advance. They are MaxMulSK, OpenBLAS, Apple Accelerate SGEMM and vDSP. Use the same revisions, four seeds and paired scoring as above with six entries per round. Keep these numbers separate from the 128 sizes with 14 rivals.

| Panel | 64 shapes per panel | Multiply-adds per batch |
| --- | --- | ---: |
| column | N = 1, K from 2049 to 8192, half with 1 to 16 rows and half with 17 to 512 | 8 million |
| narrow | N from 2 to 4, K from 128 to 8192, half with 1 to 16 rows and half with 17 to 128 | 8 million |
| long_dots | All 1 to 4 rows by 1 to 4 columns. One K in each interval ending at 12544, 16384, 32768 and 65536, starting at 8193 | 4 million |
| wide | M from 17 to 256 and K from 193 to 768. Half use 512, 1024, 1536 or 2048 columns and half vary those widths by 1 to 63 | 800 million |

```sh
python3 tools/apple-pairs/fresh.py build/focus --focus --build build/after --previous build/before --table
python3 tools/apple-pairs/fresh.py build/focus --focus
```

## Reusing packed inputs

This [separate comparison](reuse.py) asks how changes affect callers who already hold a packed B or two packed operands. It has no external rivals. Its [160 sizes](reuse.txt) include the 90 original ranking entries in their original order, 40 additional clipped rectangles and 30 aligned controls. These sizes are known during development.

- `ab` times the complete packed-AB call on two existing packed matrices.
- `b` times the packed-B call, including converting A inside the call.
- `one` times the ordinary call, including all packing.

The [adapter](reuse.inc) prepares the shared packed operands with the earlier library, checks the layout and checks the contents again after timing. Each version receives the same inputs and output space. Time starts after the caller has created the specified inputs. Keep each API’s results separate.

```sh
python3 tools/apple-pairs/reuse.py build/reuse --before build/before/cob.dylib \
  --after build/after/cob.dylib --list tools/apple-pairs/reuse.txt --table
python3 tools/apple-pairs/reuse.py build/reuse
python3 tools/apple-pairs/test_fresh.py
```

Use 24 alternating pairs per seed, targeting two billion multiply-adds per batch. The first two seeds (16391 and 22052) and the last two (31463 and 43216) each cover both list directions. A ratio above one favors the new library. Tables report the paired median, medians by half, a 95% resampled interval, the two-sided exact sign test and the coefficient of variation of paired ratios. The sign test ignores ties. These summaries describe one machine. Consecutive timings can be correlated.
