# Kernels and build options

COB chooses a kernel on each public call using the matrix dimensions, leading dimensions, build options and CPU features. The Apple one-shot path also samples long dot products to choose a reduction strategy. The one-shot call includes temporary packing and workspace. The packed APIs let the caller keep a packed B, or both packed operands, across calls. [Public interface](../include/cob_gemm.h)

[Reuse inputs](#reusing-inputs) · [Build options](#configuring-a-build) · [Dispatch order](#dispatch-order) · [Native kernels](#native-kernels) · [Strassen](#strassen-and-winograd) · [Hopcroft–Kerr](#hopcroftkerr)

## Reusing inputs

When B stays fixed, pack it once. Call the packed multiply for each A, then free B after the last use. Pass an empty descriptor to the packer. Repacking a live descriptor loses its allocation.

```c
cob_packed_b_f32 packed_b = {0};
if (cob_sgemm_pack_b(&packed_b, k, n, b, ldb) == 0) {
    /* Repeat this call with other A and C buffers while B stays fixed. */
    cob_sgemm_rowmajor_packed_b(m, n, k, a, lda, &packed_b, c, ldc);
    cob_sgemm_free_packed_b(&packed_b);
}
```

Callers reusing both operands can use `cob_sgemm_pack_a` and `cob_sgemm_rowmajor_packed_ab`. Release each packed object with its matching free function. [Public C API](../include/cob_gemm.h)

## Configuring a build

The options in the table below configure the FP32 library. Pass them to CMake as `-DNAME=VALUE` or to Make as `NAME=VALUE`. The following build uses sequential OpenBLAS for Strassen subproducts on Linux.

```sh
cmake -S . -B build-openblas -DCMAKE_BUILD_TYPE=Release \
  -DCOB_ENABLE_PORTABLE_STRASSEN=ON \
  -DCOB_ENABLE_RECURSIVE_STRASSEN=ON -DCOB_BLAS_LEAF=OPENBLAS
cmake --build build-openblas --parallel
OPENBLAS_NUM_THREADS=1 ctest --test-dir build-openblas --output-on-failure
```

| Option | Default | Use |
|---|---|---|
| `COB_STRASSEN_SME` | `AUTO` | On native Apple arm64, probe for the MaxMulSK-derived SME leaf. `ON` requires a compatible compiler. Make accepts a separate `COB_SME_CC`. |
| `COB_ENABLE_APPLE_MEDIUM_WIDE` | `OFF` | Apple SME kernel for 24–55 output rows, 1024–4096 columns and reduction depths of 96–384. |
| `COB_ENABLE_N2_SMALL` | `OFF` | Small-matrix kernel tuned on Linux Arm Neoverse N2. |
| `COB_ENABLE_X86_STREAM_B` | `OFF` | Linux x86-64 packed-B kernel for wide outputs. Dispatches to AVX-512F or AVX2/FMA on supported CPUs. |
| `COB_ENABLE_X86_MEDIUM_ROUTE` | `OFF` | Reuse packed A panels on selected medium, wide Linux x86-64 products. |
| `COB_ENABLE_PORTABLE_STRASSEN` | `OFF` | One level of Strassen on eligible large native x86-64 and Arm64 products. |
| `COB_ENABLE_RECURSIVE_STRASSEN` | `OFF` | Add a second Winograd level on eligible Linux products. Requires portable Strassen. |
| `COB_BLAS_LEAF` | `NONE` | Select `OPENBLAS`, `MKL` on Linux x86-64, or `ARMPL` on Linux Arm64 for eligible Strassen subproducts. `COB_ENABLE_OPENBLAS_LEAF=ON` also selects OpenBLAS. |
| `COB_ENABLE_ALIGNED_WINOGRAD` | `OFF` | Align terminal Winograd products on big rectangles. Requires portable and recursive Strassen and a selected BLAS provider. |
| `COB_ENABLE_HK15` | `OFF` | Compute an eligible 2 × 3 × 3 block product with fifteen subproducts. |
| `COB_ENABLE_HK15_RAGGED` | `OFF` | Enable HK15 on the divisible interior and compute the remaining rows, columns and reduction terms separately. |

An additional CMake-only option, `COB_BUILD_CHECKED_INT8=ON`, builds the separate `cob_checked_int8` shared library on Linux x86-64 and Arm64. Its C entry point checks each eligible product and takes a caller-supplied FP32 fallback. [Build, install and call the checked integer library](checked-int8.md)

## Dispatch order

Start near the end of [`src/gemm.c`](../src/gemm.c). The one-shot entry and the packed entries use separate routes.

1. **One-shot entry.** In a default build, `cob_sgemm_rowmajor_base` compiles as `cob_sgemm_rowmajor`. With [HK15](../src/cob_hk15.inc) enabled, a wrapper tries the 15-product algorithm first.
2. **Numerical checks.** On eligible Apple SME products the base function handles narrow outputs and checks for inputs that need a different reduction order. It can run the ordinary multiply first and recheck suspect results. See [dot sampling](../src/cob_dot_pattern.inc) and [accuracy checks](../src/cob_sme_accuracy.inc).
3. **Ordinary multiply.** `cob_sgemm_ordinary` tries the enabled kernels in order. A successful route returns immediately. If none completes the product, `cob_sgemm_rowmajor_fallback` tries available native kernels, then packs B. If packing fails it uses the scalar reference.

The packed B and packed A+B calls start at `cob_sgemm_rowmajor_packed_b` and `cob_sgemm_rowmajor_packed_ab`. They can use the [SME reuse kernel](../src/cob_sme_reuse.inc) or [AMX panels](../src/cob_amx_panels.inc) before the [packed fallback](../src/cob_packed_fallback.inc).

| To inspect | Start here |
|---|---|
| Apple shape and stride decisions | [AMX dispatch](../src/cob_amx_dispatch.inc) · [Panel thresholds](../src/cob_apple_shapes.inc) |
| Apple tile code | [AMX packing and tiles](../src/cob_amx_tiles.inc) · [SME panels](../src/cob_sme_panels.inc) · [Streaming pipeline](../src/cob_sme_pipeline.inc) |
| Arm and x86 kernels | [NEON](../src/cob_neon_tiny.inc) · [AVX2 and AVX-512](../src/cob_x86_tiles.inc) · [Blocked panels](../src/cob_blocked_leaf.inc) |
| Correctness and edge cases | [Public API tests](../tests/test_gemm.c) · [Apple pipeline tests](../tests/test_apple_pipeline.c) |

The `.inc` files compile inside their parent source file. This keeps helper functions visible to the optimizer and lets the [paired benchmark](../tools/paired_ab_bench.sh) compile two copies of `gemm.c` with distinct symbol names. Keep each copy beside its own include files. The [SME leaf](../third_party/maxmulsk/strassen_leaf.c) compiles separately with its own target flags.

## Native kernels

On Apple Silicon, the default build probes for SME2.1 and a 16-lane streaming vector. Where available, the one-shot dispatcher selects a kernel for the size and strides of the product. The common full tile is 16 rows by 64 columns. All work, including preparation of the next tile, runs on the calling thread.

- **Small products.** [NEON](../src/cob_neon_tiny.inc) avoids entering streaming mode. Aligned 8 × 8 tiles use it up to 4,096 multiply-adds. A single column with fewer than 64 terms can reuse the same vector across eight rows. For short strips the kernel keeps B in registers and streams over A. For other shapes COB rounds the output dimensions to multiples of four when estimating the work. The budget rises for K of eight or less. Compact SME products use a spare accumulator tile to transpose A or share packed A between horizontal and vertical output tiles.
- **Wide outputs.** While computing a group of 64, 128 or 256 columns, the kernel copies the next group of B into a second buffer. When there are enough full tiles left, they also prepare the next depth slice of A. On a product with three row tiles, each tile can prepare four rows of the next 64-column panel every twelve depth steps. For some medium widths the first two output tiles prepare both the next block of rows from A and the next columns of B. With few rows and a smaller B the kernel reads B directly. It can split off the last one to three rows for vector multiply-adds, avoiding an almost empty outer product.
- **Tall outputs.** On eligible stripes with at least 80 rows, 256 columns and 192 reduction terms, four 16-row tiles share the work of copying B. Later tiles reuse the same B buffer. The first two tiles of each following row block can prepare the next rows of A. The kernel balances long reductions across depth slices to avoid paying for a full pass over C for a handful of terms. For deep products with more than 1024 columns, this path holds at most 768 columns of B at a time, using up to 6 MiB for that panel.
- **One to four columns.** The [dot kernels](../src/cob_sme_dots.inc) share 1024 FP32 partial sums in ZA. For a single column they load groups of four rows of A and multiply each group by the same vector from B. Short products can cover 64 rows at a time with 16 partials each, or 32 rows with 32 partials. Longer reductions use 64 partials per output. On large matrix–vector products the kernel prefetches A. For row strides close to a multiple of 512 floats, it reads four adjacent groups before moving to the next rows to avoid cache conflicts. A partial four-row group reuses an active input row for unused lanes and writes only the requested rows. For two to four compact columns, COB can deinterleave B once and reuse each row of A for all the columns. With up to 1088 terms, the kernel can assign one tile per column and use 16 partials per output. A two-column product then fits 32 rows in ZA. For deeper reductions each group of four outputs shares four tiles. The kernel folds each tile separately and combines pairs of tiles before storing in row order.
- **Short strips.** The [vector kernel](../src/cob_sme_pipeline.inc) uses four partial sums per output on selected products with two to four rows and up to 64 columns. It reuses each row of B across all the output rows. Each group of four terms sends one term to each sum. The kernel combines the sums in pairs after 128, 256 or 512 terms. The [rounding bounds](../tools/apple-pairs/chains.py) assume unit inputs. Above 1952 terms the kernel also checks that every value in A has magnitude at most 0.5. The usual checks for cancellation still apply.
- **Very few rows.** For up to eight rows, indexed multiply-adds can apply a single element of A to 64 elements of B at a time. A single output row can use all of ZA for 1024 consecutive columns. It sums at most 128 terms per bank before combining them. With five to sixteen rows the kernel can transpose A in a 32 KiB buffer and read B once per group of rows. For eight to sixteen rows and 65 to 512 columns it can compute the first 64 columns as it transposes A. Later columns reuse that copy. At the right edge, the kernel issues only the outer products needed for the remaining groups of 16 columns. It keeps the same summation order for every output. For large panels it prefetches two cache lines for each upcoming 64-column slice and adds the previous output directly in ZA.

The [tile selectors](../src/cob_sme_plan.h) and [streaming kernels](../src/cob_sme_pipeline.inc) share the same eligibility rules as the benchmark's one-shot route probe. `COB_ENABLE_APPLE_MEDIUM_WIDE` retains the earlier optional path for its eligible shapes. `COB_DISABLE_APPLE_AMX=1` disables the Apple AMX dispatch, including this SME path.

Arm64 also has an 8 × 8 NEON kernel. On Linux x86-64, COB can select AVX-512 or AVX2/FMA at runtime. The optional streamed-B kernel covers 24–160 rows, 1024–4096 columns and depths of 96–384, with at least eight columns per row and at most 49,152 elements in A. [x86 installed-library comparison](audits/2026-11-25-ranking/stream-b-release/README.md)

### Reusing packed operands

The Apple [packed-input kernel](../src/cob_sme_reuse.inc) reads the library’s existing 32-wide panels. A 32 × 32 output tile fills the four FP32 tiles in ZA. Predicates limit reads and writes to the requested output, including when the caller uses only a prefix of either packed operand. The last depth term is handled separately when K is odd.

- With **B packed**, COB transposes at most 128 rows and 4,096 terms of A into 2 MiB of temporary storage and reuses that block across the output columns.
- With **both operands packed**, it reads both panels directly and allocates no scratch space.
- When K exceeds 4,096, the next block reloads the partial sums into ZA before the first multiply. This preserves the FP32 addition order across blocks. Starting the block at zero and adding the two results afterward changes the rounding.

The [selector](../src/gemm.c) favors this path on partial or unaligned output, deep tall products and some wide products with packed B. It keeps existing kernels for aligned squares. The packed calls have their own [comparison](../tools/apple-pairs/confirmation.md#reusing-packed-inputs) and do not run the input checks described below.

### Apple accuracy on long reductions

The [input check](../src/cob_sme_accuracy.inc) starts at K = 302. A chain of 301 fused multiply-adds has a worst-case roundoff budget below 0.002 for inputs of magnitude at most one with round-to-nearest. For some products at K = 302–408, the kernel first checks a prefix of 16 to 272 reduction terms. It verifies that every value in this prefix has magnitude at most 0.5 on either all rows of A or all columns of B. If so, the partial sums grow more slowly and the chain still fits this budget. If the first four values checked all have the same magnitude, COB keeps the full pattern check. A small constant prefix can hide large terms that cancel later.

For **5 to 16 rows and more than 64 columns**, COB can bound the error by splitting K into groups of 64 to 256 terms. Each group starts from zero. COB then adds the partial results in order. With both inputs bounded by one, the fixed limits cover K = 512 through 1184. If every entry of A has magnitude at most 0.5, they reach 2048. For one to four rows COB starts using these groups above 1536. The [rounding check](../tools/apple-pairs/chains.py) includes the separate odd and even sums of the one-row kernel.

Beyond the fixed limits COB can check **each row of A** against the rounding budget. When B is bounded by one, the sum of absolute values through a position of A bounds every exact dot prefix up to that position. COB rounds this sum up in groups of 16, with extra room for earlier rounding errors. The 0.002 budget accounts for the rounding of every fused multiply-add and every addition. All rows must pass. This can cover K through 1664, and through 2752 on wide products with smaller values. A four-value sample only decides whether to try the longer check. The full row bound includes any incomplete group at the end. When the bound is too high, the usual input checks still run.

The one-column kernel uses many independent partial sums. It combines pairs of tiles before the last balanced additions. For the 64-, 32- and 16-row versions, [summing the local rounding bounds](../tools/apple-pairs/chains.py) gives respective absolute errors below 0.00180, 0.00197 and 0.00170 through K = 1088, 1536 and 2048 under the same assumptions. This moves the one-column check to K = 2049 when the kernel is enabled. Through K = 4095 it checks runs and, starting at K = 3072, additional sign windows.

With **one contiguous column** and a contiguous result, COB can keep four partial sums per row after the ZA folds. It widens each to FP64, combines them across depth slabs and rounds the completed dot once to FP32. For K = 4096 it uses four slabs of 1024 terms. Through K = 5632 it can use eleven slabs of 512 terms, and through K = 7936 it can use 31 slabs of 256. If every entry of B has magnitude at most 0.5, it can use eight slabs of 1024 through K = 8192. The largest of these bounds is below 0.00198.

With **two to four compact columns**, even one output row can use the dot kernel. The 16- and 64-partial bounds apply through K = 2048. Up to 128 rows can use three 1024-term slabs through K = 3072, and up to 32 rows can use seven 512-term slabs through K = 3584. If every entry of B has magnitude at most 0.5, two slabs of 2048 also fit, or six of 1024 for at most 16 rows. These bounds include rounding when adding each subsequent slab to C. If deinterleaving B needs an allocation and it fails on these paths, COB computes the result in FP64.

With up to 16 rows, longer reductions can store up to 64 running sums in FP64. After each slab COB widens its FP32 results and adds them to these sums. It rounds back to FP32 once at the end. At full input range this covers K through 4608 with 512-term slabs and through 6144 with 256-term slabs. With two columns or at most four rows it can use 128-term slabs through K = 7296. If B is bounded by 0.5, 512- and 256-term slabs reach 9728 and 12544 respectively. The same [rounding check](../tools/apple-pairs/chains.py) covers these cases.

For a handful of long dots, the [NEON kernel](../src/cob_neon_deep.inc) reads B directly. It widens both inputs before multiplication, accumulates in FP64 and rounds once at the end. The direct path covers up to four rows, or eight with two columns. With input magnitudes at most one, the rounding bound stays below 0.00196 through K = 65536.

At K = 65537, even a correctly rounded FP32 result can miss the 0.002 cutoff. For example, take 65536 products equal to one and one product equal to 1/256. The sum falls halfway between consecutive FP32 values. Rounding either way gives an absolute error of 0.00390625.

For longer products COB estimates how much the terms of a dot product reinforce or cancel each other. It samples up to 16 rows and columns at up to 64 depth positions. The check looks for aligned dots, repeated magnitudes, mostly empty lines, and inputs that put almost all their weight on different parts of K. For 64 samples, COB also checks each operand separately. If the root mean square reaches 0.5 and 24 or more nonzero magnitudes match one of the previous two, COB requests a wider sum. An unsampled line can make the odd and even partial sums large even when they almost cancel. Large products and some vectors get a further check for cancellation between groups of four samples. Both adding quadrants in Strassen and rounding successive increments in the same direction can magnify the error.

One [outlying pair](../tools/apple-pairs/outliers.py) can escape the sample. COB checks short runs in the cheaper input first and can skip the second input when the first looks ordinary. It checks both ends and probes every 241 terms starting at index 113. Each probe can expand from four to eight terms. The latter checks for magnitudes within 1/16 of their maximum, or a much tighter spread on every other value. At K ≥ 1024 it also checks four terms near the middle. It looks for low variation and for signs that repeat every four terms. When the sampled dots are correlated, a repeating pair of magnitudes within 512 terms can trigger wider sums.

Two unrelated-looking vectors can reinforce each other for part of a dot product and then cancel. When K ≥ 512, M ≥ 5 and N ≥ 16, an otherwise ordinary product can get a [sign check](../src/cob_sme_signs.inc). It splits 48 signs per vector into four interleaved bands. A pattern and its complement go into the same bucket. COB reuses the 48 sign comparisons and checks 80 more terms. If the pair still looks close, it checks the preceding 64 terms. A match needs at most 44 disagreements after allowing for a sign flip and at least 96 nonzero products in the full 192 terms. The index covers at most 16,384 rows at once.

A nearly constant product can also come from two varying magnitudes. In that case the absolute ratio of two adjacent entries in a row of A is close to the inverse ratio in the corresponding column of B. The [ratio check](../src/cob_sme_ratios.inc) indexes three pairs per row at a time, in blocks of 1,024 rows. A matching key prompts a check of the actual products. At least 12 of 24 magnitudes must fall within 0.0125% of the target. With at most four rows and at least four columns, COB compares the two products in four adjacent columns before dividing. Only groups with a close pair need the key and window checks. COB probes halfway through the reduction and at three quarters. At K ≤ 1536 it also probes at three eighths.

Each link in the row index uses 16 bits. The bucket identifies the low 12 bits of the key for a given pair. The link stores the remaining four bits, the pair number and the row offset. The stack tables occupy 14 KiB. For larger products, up to 256 KiB of optional workspace shortens the chains and saves column keys for reuse. If allocation fails, the same search runs with the smaller tables and computes column keys as needed.

One unusual row or column can also make many additions round in the same direction. For reductions of 302 to 2047 terms that still need screening, COB looks for four nearly equal nonzero magnitudes starting halfway through any row of A or column of B. A match calls for a wider sum. The [rounding tests](../tools/apple-pairs/transitions.py) vary the rounding offset as the sum grows and check every output against the four possible reference sums.

For K from 512 to 1536 and at least two output columns, COB first looks for large magnitudes sustained over 32 to 224 terms on the cheaper side. It estimates the scale from the first 16 entries. A lower scale needs fewer terms to reveal an outlier. Very different scales bypass this filter. The sign check runs independently because interruptions can cover both magnitude samples. The [transition tests](../tools/apple-pairs/transitions.py) include interruptions and varying background scales. These samples can miss a pair.

A separate ratio check starts one quarter of the way through the dot. It covers the candidates above through K = 1536. At K = 302 to 768 it also checks for a row or column with 32 consecutive magnitudes reaching 0.25 through K = 512 or 0.15625 above that. This can catch a pair even if gaps cover every later probe. At larger depths, a correlated sample or matching sign runs can also trigger the quarter check before COB chooses a shorter FP32 reduction. These checks are estimates. They do not prove an absolute error bound for arbitrary inputs.

When M and N are between 128 and 1536 and K is between 512 and 1535, COB can run the sign and ratio checks after the ordinary multiplication while the inputs are in cache. It does this only for an ordinary sample with no run in the first input checked. Possible fixed-point and Gram products keep their usual order. If either check finds a risky pair, COB recomputes the result in FP64 before returning.

At K ≥ 3072, [additional windows](../tools/apple-pairs/windows.py) can reveal cancellation even when the middle of the reduction consists of unrelated terms. The check compares a 16-bit sign pattern with its counterpart and complement. With up to four columns and 16,384 rows, COB compares these keys directly without allocating an index. A possible match prompts a larger check over 80 terms. The Gram kernel checks more windows because each pair of input rows also appears as a pair of columns.

Occasionally a few rows and columns in mixed data look nearly constant. For sufficiently large products COB can compute the ordinary result with the classical kernel and recompute those rows and columns in FP64. Strassen could spread an exceptional input across quadrants. Each repair gathers at most 256 rows or columns and at most one in 32 of either dimension. The gather buffer is limited to 32 MiB. If too many lines qualify or allocation fails, the whole calculation uses the wider sum.

COB can switch to short classical reductions, combine groups of 64 to 256 FP32 terms in FP64 for long reductions, or use [FP64 SME arithmetic](../src/cob_sme_wide.inc). When an ordinary product has K ≥ 4096, COB also looks for unexpectedly large results. It recomputes isolated entries in FP64 and can recompute a whole 128 × 256 tile when many entries in it are large. If the guarded path runs out of workspace, 64 doubles on the stack suffice to finish it.

Inputs and outputs stay FP32. These checks can cost substantial time on structured inputs. The bounds above apply only to the specified reductions. Sampling and result thresholds cannot guarantee a fixed absolute error for arbitrary data. Compare the [stress cases](../tools/apple-rank/stress.py) separately from the warm signed-input timings.

### Two input-dependent shortcuts on Apple

- **Fixed-point inputs.** COB can try [signed integer outer products](../src/cob_sme_fixed.inc) for M, N and K of at least 128 and K ≤ 65,536. It estimates one power-of-two step per operand between 2⁻¹⁶ and 2¹⁵. While packing, it reconstructs every FP32 input from the integer times that step and compares all bits. A mismatch abandons the shortcut before any write to C. Values in [−128, 127] fit in a byte. A halfword path also accepts +128. Every partial sum has magnitude at most 65,536 × 128² = 2³⁰, so signed 32-bit accumulation is exact. The final conversion to FP32 rounds once and the exact binary scaling restores the units. The packed buffers together are limited to 128 MiB.
- **Gram products.** If the output is square and a sample indicates that B may equal Aᵀ, COB [checks the entire transpose](../src/cob_sme_gram.inc) before using symmetry. For mixed signs, it can pack one operand while accumulating row norms in FP64. It works in 32 × 32 tiles below and on the diagonal, adds up to 512 terms at a time and mirrors the completed off-diagonal tiles. It checks growing partial sums and restores the diagonal from the norms. The packed operand is limited to 128 MiB. Strongly correlated rows can use blocks of FP64 products instead. The flat row and quarter checks also apply before using FP32 symmetry because a small final value can hide large intermediate sums. A failed check returns to a full multiplication.

Both shortcuts use the ordinary one-shot function, include verification on every call and require the corresponding hardware features. A benchmark route inferred from a sample describes a candidate. Full verification and allocation can change the path inside the timed call.

## Strassen and Winograd

One level of Strassen replaces eight half-size products with seven. On Apple SME2.1 the [fused implementation](../src/cob_sme_strassen.inc) forms the inner sums and differences while packing. It writes the first four products straight to the output quadrants, forms the difference M1 − M2 before adding M3 and keeps a column block of temporary output for M5. This order avoids cancelling two copies of a potentially much larger M4.

In the default Apple build the fused square crossover is 2560. Eligible rectangles require a harmonic mean of at least 3072, a shortest dimension of at least 1536, an aspect ratio of at most 8 and a combined area of at most 2²⁸ elements across A, B and C. The fused path caps M and N at 16384 and K at 32768. When M, N and K each reach 1536, an incomplete 32-row or 32-column output tile selects the classical kernel. On 16 such large products it was 6.0% faster on average than the previous fused path. An aligned output can still use Strassen with an odd K by adding the last depth term separately.

A second level uses 49 inner products in one streaming region. Each dimension of the even core must be a multiple of 128 between 4096 and 16384, with a harmonic mean of at least 6656. When sampled peak magnitudes multiply to more than 0.5, the two-level kernel caps the inner reduction depth at 640 terms to limit rounding in the quadrant sums. Three additional half-size matrices share the allocation with the packed panels. Failure to allocate the two-level workspace triggers a one-level retry.

| Square side | Preferred levels for ordinary signed inputs | Workspace | One-level retry |
|---:|---:|---:|---:|
| 4096 | 1 | 20 MiB | — |
| 6656 | 2 | 140.0 MiB | 34.3 MiB |
| 9344 | 2 | 277.1 MiB | 49.0 MiB |
| 16384 | 2 | 819.6 MiB | 95.6 MiB |

These figures count the fused allocation, excluding the input and output matrices. The older Apple fallback retains the 5632 and 6144 crossovers for compact squares and balanced products. Portable Strassen has a separate crossover of 1536. [Earlier Apple crossover study](audits/2026-11-25-strassen-sme.md)

On Linux, recursive Winograd handles compact square inputs from 3072 to 5120 in steps of 128. It adds 25% to the one-level temporary workspace and retries one level if allocation fails. With a BLAS provider, two levels can also handle rectangles with a shortest dimension of at least 1024, harmonic mean of at least 2048 and aspect ratio of at most 8. The core makes 49 BLAS calls. With aligned Winograd the terminal dimensions align to 16 rows, 16 columns and eight depth elements. Up to three more calls complete the depth and output fringes.

OpenBLAS needs its development headers and `openblas.pc`. Each eligible subproduct checks the current OpenBLAS thread count. For MKL use the LP64 interface, sequential and core shared libraries. For ArmPL use the sequential LP64 shared library. Set `COB_BLAS_ROOT` for a nonstandard prefix, or supply `MKLROOT` or `ARMPL_DIR`. Make the shared libraries available to the loader at runtime. COB uses its native kernel if the C or Fortran SGEMM symbols resolve to a different BLAS provider.

## Hopcroft–Kerr

HK15 splits the output rows in two and the columns and reduction dimension in three. Each child dimension must be between 768 and 1280 inclusive, and the largest may be at most 1.25 times the smallest. The regular option requires exact divisions. The ragged option also uses the largest divisible core. On eligible inputs HK15 takes precedence over BLAS-backed Winograd. In native Linux builds with fused Strassen, the HK15 child crossover is a harmonic mean of 960. The ordinary fused crossover is 1024. [Coefficient table and exact verifier](../third_party/fast-matmul)

The public implementation checks geometry, strides and overlap before considering the transformations. It switches to classical multiplication for zero rows or columns, or when the largest row or column maximum in an operand is over four times its smallest. At least three quarters of each A row and B column must reach one eighth of that operand's global maximum. This guarantees overlap at half or more of the reduction positions in every output dot. To identify strongly biased dense inputs, COB samples 16 rows, 16 columns and 64 shared depth positions. It selects the classical route when four sampled products have absolute cosine similarity above one half. Sampling can miss an unusual group of rows or columns. HK workspace allocation failure also selects the classical route.

For nonzero input magnitudes outside [2⁻⁴⁸, 2⁴⁸], COB can exactly rescale each finite operand by a power of two if the nonzero exponents in each span at most 24 powers and `K × maxabs(A) × maxabs(B)` is at most half the largest finite binary32 value. Otherwise it accumulates in binary64. Nonfinite inputs and failure to allocate scaling workspace also use binary64. The numerical effect of ordinary FP32 rounding depends on the scale and conditioning of the dot products. [Full numerical and timing study](audits/2026-11-25-ranking/hk15-stability/README.md)

To exercise the regular and ragged public paths and verify the integer identity, run these checks from the repository root.

```sh
python3 tests/check_hk15.py
python3 tests/check_hk15_ragged.py
(cd third_party/fast-matmul && python3 verify.py)
```
