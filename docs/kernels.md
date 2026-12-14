# Kernels and build options

COB chooses a kernel on each public call using the matrix dimensions, leading dimensions, build options and CPU features. The Apple one-shot path also samples long dot products to choose a reduction strategy. The one-shot call includes temporary packing and workspace. The packed APIs let the caller keep a packed B, or both packed operands, across calls. [Public interface](../include/cob_gemm.h)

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

## Native kernels

On Apple Silicon, the default build probes for SME2.1 and a 16-lane streaming vector. Where available, the one-shot dispatcher selects a kernel for the size and strides of the product. The common full tile is 16 rows by 64 columns. All work, including preparation of the next tile, runs on the calling thread.

- **Small products.** [NEON](../src/cob_neon_tiny.inc) avoids entering streaming mode. Aligned 8 × 8 tiles use it up to 4,096 multiply-adds. For other shapes COB rounds the output dimensions to multiples of four when estimating the work. The budget rises for K of eight or less. Compact SME products use a spare accumulator tile to transpose A or share packed A between horizontal and vertical output tiles.
- **Wide outputs.** While computing a group of 64, 128 or 256 columns, the kernel copies the next group of B into a second buffer. When there are enough full tiles left, they also prepare the next depth slice of A. With few rows the kernel can read B directly. It can split off the last one to three rows for vector multiply-adds, avoiding an almost empty outer product.
- **Tall outputs.** A resident B panel lets the first two tiles of each row block prepare the next rows of A. The kernel balances long reductions across depth slices to avoid paying for a full pass over C for a handful of terms.
- **One to four columns.** The [dot kernels](../src/cob_sme_dots.inc) keep 64 partial sums per output in ZA. For a single column they load groups of four rows of A and multiply each group by the same vector from B. For two to four compact columns, COB can deinterleave B once and reuse each row of A for all the columns. The reduction reads groups of ZA columns and sums across the partials before storing in row order.
- **Very few rows.** For up to eight rows, indexed multiply-adds can apply a single element of A to 64 elements of B at a time. The kernel starts new partial sums every 256 depth terms, adding the previous result at the end of the slice.

The [tile selectors](../src/cob_sme_plan.h) and [streaming kernels](../src/cob_sme_pipeline.inc) share the same eligibility rules as the benchmark's one-shot route probe. `COB_ENABLE_APPLE_MEDIUM_WIDE` retains the earlier optional path for its eligible shapes. `COB_DISABLE_APPLE_AMX=1` disables the Apple AMX dispatch, including this SME path.

Arm64 also has an 8 × 8 NEON kernel. On Linux x86-64, COB can select AVX-512 or AVX2/FMA at runtime. The optional streamed-B kernel covers 24–160 rows, 1024–4096 columns and depths of 96–384, with at least eight columns per row and at most 49,152 elements in A. [x86 installed-library comparison](audits/2026-11-25-ranking/stream-b-release/README.md)

### Apple accuracy on long reductions

On the Apple one-shot path, K of at least 320 triggers an input check. For a single output column the threshold is 4096. Below it the one-column dot kernel limits each of 64 partial sums to 24 terms before combining them.

Up to 16 sampled rows and columns share up to 64 depth positions. The check looks for aligned dot products, small variation or repeated magnitudes in both inputs, and mostly empty rows or columns. With 64 samples, the squared ratio of the L1 and L2 norms also estimates how many terms carry most of the weight. Large outputs and certain long products with up to four rows get an additional check for cancellation between groups of four samples and little overlap of nonzero values. These patterns can amplify error when adding quadrants or rounding many terms in one direction.

COB can switch to short classical reductions, combine partial sums in FP64, or use [FP64 SME arithmetic](../src/cob_sme_wide.inc) when the hardware supports it. Inputs and outputs are still FP32. If allocation fails during a guarded computation, COB can recompute the product using a stack buffer of 64 doubles. These paths can be slower. Sampling cannot guarantee a fixed absolute error for arbitrary inputs. Compare the [stress cases](../tools/apple-rank/stress.py) separately from the warm signed-input timings.

## Strassen and Winograd

One level of Strassen replaces eight half-size products with seven. On Apple SME2.1 the [fused implementation](../src/cob_sme_strassen.inc) forms the inner sums and differences while packing. It writes the first four products straight to the output quadrants, forms the difference M1 − M2 before adding M3 and keeps a column block of temporary output for M5. This order avoids cancelling two copies of a potentially much larger M4.

In the default Apple build the fused square crossover is 2560. Eligible rectangles require a harmonic mean of at least 3072, a shortest dimension of at least 1536, an aspect ratio of at most 8 and a combined area of at most 2²⁸ elements across A, B and C. The fused path caps M and N at 16384 and K at 32768. A large product with an incomplete 32-row or 32-column output tile normally uses the classical kernel directly. For those incomplete tiles a fused level is possible once all three dimensions reach 4096 and their harmonic mean reaches 6144, subject to the other limits. An odd final depth term can be added separately.

A second level uses 49 inner products in one streaming region. Each dimension of the even core must be a multiple of 128 between 4096 and 16384, with a harmonic mean of at least 6656. Three additional half-size matrices share the allocation with the packed panels. Failure to allocate the two-level workspace triggers a one-level retry.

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
