## Historical May-era conclusion (superseded)

COB is very competitive in its exact current scope. The qualified claim now is:
fastest among tested licensed/open-source baselines on the routed shape ranges
for single-thread FP32 row-major GEMM. MpGEMM remains a source-available
calibration target with unclear licensing and still wins some one-shot `m = 64`
shapes. Accelerate also remains ahead on a few small/medium cases, especially
where one-shot pack overhead dominates.

The current working loop is: route-aware grid sweep, gap ranking, paired A/B
candidate probe, cold/holdout validation, then either a narrow source change or
a rejection note. That loop has produced the public packed-AB repeated-use path,
skinny SME B-reuse generalization for `m = 64/96/128`, the `m = 64, k = 512`
threshold and mid-width extensions, m64 high-K SME N-chunking for
`3584 <= n < 4096`, B-pack prefetching, packed-B large-square and `m = 384`
blocking, small-A packed-B B-panel traversal, medium SME direct routes in the
`n = 1280..1472` band, high-K AMX packed-path fallbacks, and several public
packed-B AMX fallbacks for shapes where SME lost.

The latest C-level attempts to close the remaining m64 large-K calibration gap
did not hold up: B-panel-first SME direct traversal, prefetch locality changes,
epilogue branch hoisting, broad compiler unrolling, and `-mcpu=native` were all
neutral, noisy, or regressive. The remaining gap is therefore still best treated
as an SME kernel scheduling problem, likely requiring a dedicated fixed-shape
kernel or assembly rather than more dispatch gates. Current correctness
coverage is 371 GEMM shapes.

Historical post-`5e6da0a` rejected/probed follow-ups:

- Successful tuple-B load/store follow-up: ACLE tuple `svld1_x4` / `svst1` was
  tested in `/private/tmp/cob_tuple_b_exp` and passed all 37 tests. The full
  tuple experiment improved several blockers, with repeat-25 medians of
  `64x24576x1536` 975.14 GF/s, `64x7168x2048` 1029.62 GF/s,
  `64x7168x16384` 980.65 GF/s, `64x4096x7168` 982.00 GF/s, and
  `64x2112x7168` 1214.90 GF/s, but regressed `64x32768x512` to
  767.23 GF/s. The main selective patch keeps tuple direct strided and tuple
  `m = 64` B-reuse except long-`n`, `k = 512`, which stays on the old helper.
  Selective validation passed `make test` across 37 shapes and
  `git diff --check`. Focused repeat-25 selective medians were
  `64x24576x1536` 971.42 GF/s, `64x7168x2048` 1017.35 GF/s,
  `64x7168x16384` 988.00 GF/s, `64x8192x1024` 999.76 GF/s,
  `64x4096x7168` 989.23 GF/s, and `64x2112x7168` 1210.35 GF/s;
  `64x32768x512` was noisy, but A/B repeat-31 measured default 896.28 GF/s
  versus selective 916.16 GF/s.
- Direct-SME-wide worktree `/private/tmp/cob_sme_direct_wide_exp` disabled wide
  B-reuse and let direct strided SME cover `n >= 7168, k >= 1024`. It passed
  all 37 GEMM tests, but repeat-25 one-shot results were much worse on wide
  shapes: `64x24576x1536` median 437.31 GF/s, `64x7168x2048` 637.61 GF/s,
  `64x7168x16384` 610.06 GF/s, and `64x8192x1024` 564.24 GF/s. Reject.
- Compile-time `NC` probes for `m = 64` B-reuse did not produce a commit-worthy
  default. `NC = 256` improved some medians in one run but hurt or was noisy
  for `64x32768x512`; `NC = 512` looked modestly better in repeat-25, including
  `64x24576x1536` median 950.59 GF/s, `64x7168x2048` 997.37 GF/s, and
  `64x8192x1024` 1024.56 GF/s, but repeat-31 was inconclusive/noisy.
  `NC = 768` was not better. No source commit yet.
- `703de33` (`Tighten m64 SME reuse chunks`) revisited the `m = 64` B-reuse
  chunk size after tuple B loads/stores landed in `10849f3` and were documented
  in `3cb1ee2`. Retesting `COB_SGEMM_M64_SME_REUSE_NC=512` showed it had become
  a consistent win over the previous `1024` chunk size for the tuple-era
  B-reuse path. Before the source commit, `make test` passed all 37 shapes,
  `make all` rebuilt, and `git diff --check` passed. Focused repeat-25 after
  the source change measured `64x4096x7168` 1029.05 GF/s, `64x7168x16384`
  1029.47 GF/s, `64x24576x1536` 936.58 GF/s, `64x7168x2048` 1013.51 GF/s,
  `64x32768x512` 935.72 GF/s, `64x2112x7168` 1235.82 GF/s, and
  `64x8192x1024` 1053.72 GF/s. This improves the tuple-era B-reuse route, but
  MpGEMM still remains ahead on some shapes, especially `64x4096x7168`,
  `64x7168x16384`, and `64x8192x1024`.
- `47e5e7a` (`Tune long wide m64 SME chunks`) followed up after `703de33` made
  `NC = 512` the default. A narrow long-wide gate was tested and committed:
  use `COB_SGEMM_M64_SME_LONG_WIDE_NC=256` only when `m = 64`, wide B-reuse
  applies, `n >= 24576`, and `k == 1536`; otherwise keep `NC = 512`.
  Validation before the source commit passed `make test` across 37 shapes,
  `make all`, and `git diff --check`. Focused repeat-25 after the source change
  measured `64x24576x1536` median 1020.02 GF/s, `64x32768x512` median
  937.77 GF/s, `64x7168x16384` median 1025.75 GF/s, and `64x4096x7168`
  median 1029.62 GF/s. This targets the `64x24576x1536` MpGEMM comparison:
  MpGEMM's `O0` timing driver measured best 1042.92 GF/s and median
  853.23 GF/s in a noisy but usable separate-process run, while COB now
  measured best 1031.78 GF/s and median 1020.02 GF/s in the focused bench.
- `COB_SGEMM_M64_SME_REUSE_NC=384` was rejected after a broad paired run looked
  only weakly positive and focused validation did not hold up. Broad paired
  ratios were `64x4096x7168` median 1.0046x, mean-log 1.0080x, CI
  [0.9987,1.0223], sign-p 0.349; `64x7168x2048` median 1.0016x, CI
  [0.9960,1.0127], sign-p 0.755; `64x7168x16384` median 1.0034x, CI
  [0.9958,1.0089], sign-p 0.0596; and `64x8192x1024` median 1.0049x, CI
  [1.0006,1.0121], sign-p 0.0784. Focused validation rejected it:
  `64x7168x16384` repeat-81 median 1.0002x, mean-log 1.0002x, CI
  [0.9911,1.0077], sign-p 1; `64x8192x1024` repeat-51 median 0.9990x,
  mean-log 1.0011x, CI [0.9958,1.0068], sign-p 1. No source behavior change.
- `KC` probes also stayed uncommitted. `NC512 + KC1024` and targeted
  `k == 2048` / `k == 1024` variants were not clean enough to commit; the
  `k == 1024`-only repeat-31 gave `64x8192x1024` median 970.83 GF/s and
  `64x7168x1024` 952.86 GF/s, so reject.
- The 64x16 SME strided kernel temp worktree
  `/private/tmp/cob_sme_64x16_exp` passed all 37 tests but was much slower:
  `64x24576x1536` median 564.27 GF/s, `64x7168x2048` 708.54 GF/s,
  `64x4096x7168` 667.99 GF/s, and `64x2112x7168` 887.26 GF/s. Reject.
- Post-`030448f` direct-SME-wide route in
  `/private/tmp/cob_sme_direct_wide_exp` disabled wide B-reuse and let direct
  strided SME cover `n >= 7168, k >= 1024`. It was correct, but much slower on
  wide `m = 64` shapes, so reject.
- Post-`030448f` tuple chunk sweeps were rejected. Global `NC = 256` helped
  `64x24576x1536` but hurt broader targets, and `KC = 640`, `896`, and `1024`
  variants were worse than the current `KC = 768`.
- The `n = 2112` B-reuse gate was correct but regressed to about 995 GF/s
  median. Direct tuple SME remains better, so reject.
- The 64x16 SME strided kernel was correct but much slower. Reject.
- Panel-immediate reuse and fused-four helper variants were correct but slower.
  Reject.
- Tuple pack-only and tuple reuse-only split experiments were correct but worse
  or noisy. Reject.
- One-shot SME packed `n = 1024` plus the medium gate, low gate, and
  packed-384 experiments were correct but did not close the `768` / `1024` /
  `1280` gaps. Reject.
- Packed-B micro-experiments were rejected. `x2` loads and K-loop unroll were
  correct but slower; the first `vg4` column-store failed correctness, and the
  corrected `vg4` row-group store passed tests but lost packed-B median at
  `768`, `1024`, and `1280`.
- MpGEMM checkout `/private/tmp/mpgemm_latest` was refreshed and was already up
  to date at `8d83011`.

Historical note: this older conclusion predates the current MpGEMM license,
paired-harness methodology, skinny SME generalization, and medium-width SME
direct routes. Keep it as context for the old experiments, but use
`docs/claims.md` and the July 12 section below for the current claim boundary.
