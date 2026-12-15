# Optimization history

This log covers single-threaded FP32 multiplication, including rejected changes. Each entry describes the code and hardware at the time. See [project status](project-status.md) for the latest results and [design rules](optimization-design-rules.md) for lessons from earlier experiments.

## Earlier experiments

| Date in 2026 | What changed |
|---|---|
| [July 10–13](history/2026-07-10-13.md) | Strassen crossover, fused recombination and SME throughput limits |
| [July 9](history/2026-07-09.md) | Packing and reusing B panels with SME and AMX |
| [May 28](history/2026-05-28.md) | Gaps against Accelerate on long reductions |
| [May 27](history/2026-05-27.md) | Profiling, external libraries, SME thresholds and prefetching |
| [May 26](history/2026-05-26.md) | Wide products with 64 rows and MpGEMM calibration |
| May 6 | [Choosing kernels by shape](history/2026-05-06-routing.md) · [Packed B and large blocks](history/2026-05-06-packing.md) |
| [May 5](history/2026-05-05-skinny.md) | Skinny matrices, wide panels and prefetch distances |
| [May 4–5](history/2026-05-04-05.md) | First AMX and SME kernels |
| [May summary](history/2026-05-conclusion.md) | Early conclusions, superseded by later comparisons |

The May notes mix forward and reverse chronological order. [Commit references](history/README.md) help reconstruct the sequence.

## Timeline

December work focused on the [M5 Max comparison](audits/2026-12-13-apple/follow-up.md) and [numerical accuracy](audits/2026-12-13-apple/release/accuracy.md). The two reports cover different revisions.

### December 14, 2026 · Following up on the remaining gaps

- `eb6be26` covered cancellation within a sample and kept wider sums when allocation failed. The [first additional rounding check](audits/2026-12-13-apple/README.md#rounding-correction) went from 24 failing products to zero.
- `6721a7c` handled groups of one to four columns and small row counts directly in streaming mode. It also split the last few rows off a wide panel. Many more [narrow cases](../tools/apple-pairs/patterns.py) exposed errors at the ends of reductions.
- `470f3b1` balanced sums across the accumulator tiles and tightened the cutoffs using [bounds for each reduction order](../tools/apple-pairs/chains.py). Long reductions gained checks for unusual pairs and a way to repair individual dots or a block of C. On medium rectangles, the first two tiles started packing both operands for later tiles.
- `4f331ea` made it cheaper to reject ordinary inputs and added a [fixed-point path](../src/cob_sme_fixed.inc) with full bit checks. Approximate conversion and inferring a grid from samples alone would change the product.
- `a30ebeb` spread packing over four row tiles, verified Gram products and added a second test for strongly aligned and sign-reversed vectors. On [179,068 cancellation probes](../tools/apple-pairs/cancellation.py), failures fell from 2,376 to zero. A check on completed partial sums alone missed cases where the signs changed within a group of 512 terms.
- `6617064` avoided unnecessary repeat checks on columns with distinct magnitudes. Its [six additional accuracy suites](audits/2026-12-13-apple/README.md#additional-accuracy-checks-on-the-follow-up-build) cover 326,807 products. The [follow-up](audits/2026-12-13-apple/follow-up.md) led all 90 ranking shapes against the 14 rivals on each seed. The 55 confirmation sizes had informed the new implementation by that point.
- `3375a21` added [checks in several parts of a long dot product](../tools/apple-pairs/windows.py). All 36,798 cases passed, including 1,016 that missed the error limit on `6617064`. For occasional flagged rows and columns, recomputing just those lines in FP64 after a classical product proved faster than widening the entire product. Strassen cannot safely stand in for that first pass because it combines the affected and unaffected quadrants.
- `8b46966` reused the 32 × 32 Gram kernel for [already packed operands](../src/cob_sme_reuse.inc). Independent partial sums crossed the error limit on an input with 4,608 terms. Reloading the previous partial into ZA fixed the issue. Aligned squares stayed on their previous path.
- `fa6a85d` kept classical multiplication on large products with partial 32-row or 32-column groups. It beat the previous choice on [all 16 affected cases](audits/2026-12-13-apple/follow-up.md#following-up-on-the-large-misses). Aligned outputs continued to benefit from Strassen. A third level on the largest squares lifted throughput on a development sample, but needed over a GiB of workspace and missed the absolute error cutoff on unit inputs. It stayed out.

- `4eff938` moved small strips and shallow products to NEON and let two to four output columns share an SME tile. A sign check alone missed almost constant products when the factors varied in opposite directions. `41a7fd6` added the [changing-factor tests](../tools/apple-pairs/transitions.py) and `cfe7892` checked those products independently. The [two 262,144-product runs](audits/2026-12-13-apple/release/accuracy.csv) found 7,039 misses in `368b294` and none in `29b200a`.
- `3ea3c51` halved the storage for a row index. `ca08146` adjusted prefetch distance for the stride of a matrix-vector product. `94142ec` reused 48 sign comparisons and delayed some checks until the inputs were in cache. Removing the delayed check lost the error protection on 37 of 360 development cases.
- `cefc594` compared short sign windows directly. `a7b63c0` and `bc14e8b` split long dots into short FP32 reductions and combined the partial sums in FP64. For a handful of very long dots, `e8d1a15` did the whole operation in [NEON FP64](../src/cob_neon_deep.inc). See the [rounding bounds](audits/2026-12-13-apple/release/bounds.txt) for the applicable lengths and input limits.
- `bc14e8b` also replaced a hand-maintained test count with a counter in the checks themselves. Recounting `94142ec` gave 1,086 Apple checks against the 1,099 printed by its test program. The checks passed in both runs.
- `7bc9070` added 256 [sizes drawn from the final source revision](../tools/apple-pairs/confirmation.md). `8665d36` read B directly on wide products that fit in cache. `370ebea` checked four columns at once before building a ratio index. `c941f45` and `c9e344d` used the magnitudes in short rows to pick how many terms to sum at a time.
- `26b2486` packed B for strides close to a multiple of 512 floats. A 384 × 513 × 511 input exposed a last-column error of 0.00298. `21ca7b6` restored the four sums at the edge and preserved the original reduction order on the last few rows. `0c78488` used the first 64 output columns to do useful work while transposing A.
- `07f1212` covered repeated rounding ties, interrupted reciprocal pairs and Gram products. `8df4f5f` skipped unused 16-column groups at the right edge. `29b200a` shared B across two to four rows with four sums per dot. Applying this last change inside 512-term pieces of a longer dot crossed the error limit at K = 4,096. The version in the repository checks the full reduction first. The [exact-answer tests](audits/2026-12-13-apple/release/banks.py) cover large cancelling terms on either side and terms interleaved across the four sums.

### December 13, 2026 · Single-thread Apple kernels

- `c674894` recorded the [measurement plan and shape lists](../tools/apple-rank/protocol.md).
  The public set came from MaxMulSK. The other two lists stayed out of kernel selection. Three square sizes also occurred in separate development runs.
- `675e291` and `648ecae` split packing the next B stripe over the tiles that
  multiply the current stripe. On tall products the analogous schedule
  transposes A while computing the preceding rows. For shallow products,
  `59c193c` and `64f504d` prefetch the operands and store four output rows
  together.
- `050371c`, `d8eb1fe` and `7913da0` reduced the cost of short rows,
  short columns and long dots. Changing the signs of selected Strassen inputs
  helped a positive-input test but lost the gain when both inputs changed
  signs. The replacement samples common depth positions before choosing how
  to accumulate the terms.
- `2bbc66d` preserved the small difference between M1 and M2 in a sparse
  example. `93cefae` kept the debug build within a small caller stack.
  The guard checks cover individual row ends and beginnings.
- `512a191` removed the small-square table. `fbc78d1` uses register
  transposes for a single B panel. `b852903` uses an 8 × 8 NEON kernel
  for tiny aligned calls and shares route selection with the benchmark.
- `35e0ec1` combined the operand additions with packing in the inner
  Strassen level. The second level fits all 49 products into one streaming
  region. Stress cases with cancelling bands exposed more rounding error
  than the sampled dot alone predicted. The input check now also compares
  sums of magnitudes against squared norms.
- `8dd7d09` fixed the benchmark build for the [14-rival comparison](../tools/apple-rank/README.md).
  [Long paired blocks](../tools/apple-pairs/README.md) include a control
  that compares two labels for the exact same function.
