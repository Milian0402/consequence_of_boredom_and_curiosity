# Other Apple SME implementations

This second field uses the [same executable and score](../apple-rank/README.md). It was added after the original comparison began. Keep the two results separate. Every timing starts from unmodified compact FP32 inputs. The executable times all per-call packing, allocation and output work, checks the entire result and records CPU and wall time.

## Run

Build the [primary field](../apple-rank/README.md) at the measured revision. Use the same Apple clang setup, a native Rust compiler with Edition 2021 support, and two new folders. The extra build fetches pinned source archives. To work offline, set `EXTRA_SOURCES` to a directory of corresponding Git checkouts with their original repository names.

```sh
bash tools/apple-extra/build.sh build/extra
python3 tools/apple-extra/extra.py build/additional --primary build/field --extra build/extra --table
python3 tools/apple-extra/extra.py build/additional
```

Without the two build arguments the last command just replays the compressed timings. `--panel` accepts one of the following five names. All panels use four fresh seeds and one complete balanced cycle per seed.

| Panel | Sizes | Rationale |
|---|---:|---|
| `public` | 35 | The original MaxMulSK shapes, all with M, N and K divisible by 32 |
| `squares` | 8 | All sizes in the [apple-sme-gemm standard test](https://github.com/March-Ga/apple-sme-gemm/tree/dce2ecbadc4da9c73054d22f1390dc37c0947bb2) |
| `rows` | 160 | All entries of the [SME-GDB-GEMM registry](https://github.com/d45h71/SME-GDB-GEMM/blob/448e1b2092c9b0d274ad0e68e2751ca970467141/src/include/registry.hpp) in source order. Each has one to eight output rows. |
| `unseen` | 35 | The original confirmation sizes |
| `edges` | 20 | The original uneven-size list |

The normal target is four billion multiply-adds per batch, one billion on the short square suite and 180 million for narrow outputs. On the latter a single row can require reading hundreds of MiB from B. Every row reports the actual batch size.

## Adapters

The [runner](extra.py) lists the field for each panel. The [build](build.sh) specifies the source revisions. No external implementation is linked into COB.

- `mt` and `paper` call MTGEMM-A with one thread and the SME backend. The second uses its paper settings for direct C, A packing and prefetching.
- `electric` calls the FP32 C entry in electricapp/sme-gemm. `epack` packs B and calls its packed function, both inside the timer. These are one-worker adaptations. An [include file](serial.h) runs every Dispatch work item in order on the caller. The application normally distributes work across threads.
- `rust` calls the checked Rust BLAS SME API with its default grouping policy. It detects the CPU before the timed loop and allocates fresh A scratch inside the call. The build uses the single-threaded backend, compiled without Cargo dependencies.
- `tiles` and `tdirect` use SME2_GEMM with the upstream benchmark's 256 × 256 panels, 512 reduction block, 2 × 2 kernel and eight-way unroll. The overwrite case uses beta zero. The second version reads B directly. Both use full 32-element groups and one correction in the temporary build. With B equal to the identity, the [upstream vertical store](https://github.com/NaregAmirianMegan/SME2_GEMM/blob/52936e1631c9f12595832167ed4d6f58b8f69d14/include/sme2_gemm/sme2_za_ops.h#L136-L142) swaps the two off-diagonal 16 × 16 blocks of each 32 × 32 tile of A. Both stock variants failed the signed 256-square comparison. The [build script](build.sh) transposes the tile index as well as each tile. Only this corrected variant is eligible for timing.
- `kirby` calls KirbyMM on those same aligned groups and includes clearing the output for its accumulating kernel.
- `march` calls apple-sme-gemm for supported squares. Both workspaces and input packing are inside timing. The direct B and packed B choices follow its benchmark.
- `exact` and `gdb` use the first and second serial `row_sgemm` implementations in SME-GDB-GEMM, including their supplied assembly ABI wrappers. They are tested on their own full registry. This local comparison uses our inputs, timings and validation, separate from that project's paper protocol.

## Large squares and fast algorithms

The separate `levels` panel uses [the fastmm implementation](https://github.com/gsidebottom/logic/tree/cf93ec591556faab6d5d651b8ddb3e800184a323/matmul/fastmm). It covers the four squares in the doubling sequence in [the paper](https://arxiv.org/abs/2611.38484), from 1,728 to 13,824. Run this panel on its own with ample free memory. At the largest size the FP64 check, operands and algorithm workspace together can exceed 15 GiB.

```sh
bash tools/apple-extra/levels.sh build/levels
python3 tools/apple-extra/extra.py build/large-plans --panel levels --primary build/field --extra build/levels --table
python3 tools/apple-extra/extra.py build/large-plans --panel levels
```

The paper's planner can choose multiple worker threads and the GPU. Here [the adapter](levels.c) calls its executor with eight fixed plans. Passes run in order on the caller. Each leaf uses a single-threaded Accelerate product. Each plan is a distinct competitor, with no paid or unpaid search for a winning plan per input. The implementation retains its empty workspace capacity between calls. It recomputes every input factor and product inside the timer.

- `sw` and `twosw` use one or two of the library's accurate seven-product levels.
- `d48` uses its 48-product level with the [262-operation program](https://github.com/jgdumas/plinopt/tree/b441528b1037ec64aeb47e676190429e733ba36a/data).
- `r336`, `r363` and `r633` use the three orientations of its 40-product level.
- `r363633` and `r363363` stack two of those levels in the orders used for the largest FP32 examples in the paper. All plans here omit pipelining, parallel streams and GPU work.

These are measurements of one-thread adaptations. The paper's own M4 Pro results used other machine and threading conditions.

## Earlier comparison libraries

To revisit the [project's previous comparison list](../../docs/project-status.md), the `legacy` panel runs all 35 public shapes again. It includes present and previous COB and single-threaded Accelerate. Add [BLASFEO](https://github.com/giaf/blasfeo) with the ARMV8A_APPLE_M1 target and four Rust calls from a single library compiled for the host. Use a recent native Rust toolchain with Cargo. [Cargo.lock](legacy/Cargo.lock) pins the Rust dependencies.

```sh
bash tools/apple-extra/legacy/build.sh build/previous-libraries
python3 tools/apple-extra/extra.py build/older-field --panel legacy --primary build/field --extra build/previous-libraries --table
python3 tools/apple-extra/extra.py build/older-field --panel legacy
```

[The Rust adapters](legacy/lib.rs) call `matrixmultiply` (`mm`), `coral-aarch64` (`coral`), `gemm` with its Apple AMX option (`rustgemm`) and `tract-linalg` (`tract`). Rayon, threaded GEMM and external BLAS backends are disabled. The tract call uses views of the original matrices, chooses its native FP32 kernel, packs both operands and stores into the supplied output in the measured call. Coral and BLASFEO use the column-major identity Cᵀ = BᵀAᵀ. The raw files use the `public` prefix because they reuse that panel's exact dimensions and order.

## Three more SME configurations

A separate run covers all 90 ranking shapes against the two kernels below, plus MaxMulSK, OpenBLAS and Accelerate. Use `--variants` both for measurement and replay. The seeds and the target batch work match the other public, unseen and uneven comparisons here.

```sh
bash tools/apple-extra/variants.sh build/extra-variants
python3 tools/apple-extra/extra.py build/variants --variants --primary build/field --extra build/extra-variants --table
python3 tools/apple-extra/extra.py build/variants --variants
```

- `v92` uses [ARMv9.2-gemm](https://github.com/vlovero/ARMv9.2-gemm/tree/def9a17f5527366c37a0ad378ec06de6adfbcb93) with OpenMP disabled. It calls the Fortran entry point to compute Cᵀ = Bᵀ Aᵀ in the original buffers. The kernel reuses per-thread workspace and packs the inputs within each call.
- `hpc` and `hdirect` run the one-thread packed and direct-B [hpc-math-core kernels](https://github.com/vdeviatkov/hpc-math-core/blob/c297b0bfa8f05a85d6e0e23ac6fca20b94621985/benchmarks/sme_params.hpp) with the project's measured tile and block sizes. The [build script](variants.sh) adds a non-owning matrix constructor to an extracted copy of the header so the kernel can operate on caller buffers. It preserves all internal pack allocations and the original computational source.

## Comparing all four fields

The [combined report](compare.py) replays each raw file and checks each summary before combining four fields. It takes four folders named `next` (the primary field), `extra`, `variants` and `legacy`. It checks that all four used the same primary binaries. It combines only ratios measured against COB within the same process, shape, seed and round. It never divides times from different runs.

```sh
python3 tools/apple-extra/compare.py ARCHIVE --table ARCHIVE/field.csv
python3 tools/apple-extra/compare.py ARCHIVE
```

- `speed` uses each of the 14 original rivals in the primary field. For each additional rival it uses that rival’s full four-seed run. This gives 30 distinct configurations on the 35 public shapes and 22 on the other 55. Each shape gets one vote. An empty cell means the configuration did not run on the panel.
- `repeat_speed` also gives recurring rivals every opportunity to win on different data and against different neighbors. It takes the lowest score among all applicable four-seed comparisons. `base_repeat_speed` uses the previous COB in the same way.
- `worst_seed` is the minimum over every available field and individual seed on that shape. A value above one means COB led every such test. This is a sensitivity check that deliberately selects unfavorable runs.

Each summary column prints a lead count and geometric mean. These comparisons extend the original ranking, which remains a separate experiment. They exclude the distinct small-square, narrow-row and fast algorithm tests.
