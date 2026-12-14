// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ulaş Sertan KEMEÇ
// Adapted in November 2026 from MaxMulSK v5.1,
// https://github.com/UlasSertan/MaxMulSK/blob/7473af234eeaa79061bcc693acca77ad8a4e9c75/sme/v5/sme-1x4-fusedpack-v51.cpp
// COB changes: C11 entry point for strided Strassen half-products, fixed
// blocking, predicated partial B panels, packed Strassen sums and overlapped
// operand packing in src/cob_sme_pipeline.inc and src/cob_sme_strassen.inc.
// See LICENSE and NOTICE in this directory.

#include <arm_sme.h>
#include <arm_sve.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* Unoptimized Apple Clang can spill streaming vectors to the stack at
   each forced inline site. Let debug builds use ordinary calls instead. */
#if defined(__OPTIMIZE__)
#define COB_SME_INLINE __attribute__((always_inline)) static inline
#else
#define COB_SME_INLINE static inline
#endif

#define RESTRICT restrict
#define MAXMULSK_V51_FILL 0
#define MAXMULSK_V51_FUSE 1
#define MAXMULSK_V51_PFA 1
#define MAXMULSK_V51_PFB 0

COB_SME_INLINE size_t min_size(size_t a, size_t b)
    __arm_streaming_compatible { return a < b ? a : b; }

// Output group g of the vertical drain is four consecutive vertical slices of
// one ZA tile: tile g/4, first column 4*(g%4). Both must be compile-time
// constants -- the tile operand of svread_ver_za32 is an immediate.
#define FK_T(g) ((g) / 4)
#define FK_C(g) (4 * ((g) % 4))
#define FK_GROUP(g)                                                            \
svcreate4_f32(svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 0),         \
              svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 1),         \
              svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 2),         \
              svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 3))

// One steady step: store the group a Z set already holds, then refill that same
// Z set with the group two ahead. Store operand is consumed before the refill,
// so the two x4 store streams never wait on each other.
#define FK_DRAIN(g)                                                            \
svst1_f32_x4(p4, out + (g) * 64, s0);                                      \
s0 = FK_GROUP((g) + 2);                                                    \
svst1_f32_x4(p4, out + ((g) + 1) * 64, s1);                                \
s1 = FK_GROUP((g) + 3);

#define FK_PACK_A_WITH(SRC, STRIDE, LOAD)                                           \
do {                                                               \
    /* ---- HORIZONTAL FILL: memory -> Z -> ZA ------------- */    \
    /* No svzero_za here: every ZA element that is read back */    \
    /* below is written first -- all 16 slices of all four */      \
    /* tiles. Merging predication cannot expose stale ZA. */       \
    /* One x4 load brings the four consecutive 16-float */         \
    /* vectors of ONE source row, which land in tiles 0..3 at */   \
    /* the same slice. q0 and q1 are two independent four-Z */     \
    /* groups so a load is always in flight while ZA is */         \
    /* written. */                                                 \
    svfloat32x4_t q0 = LOAD(p4, (SRC) + 0 * (STRIDE));             \
    svfloat32x4_t q1 = LOAD(p4, (SRC) + 1 * (STRIDE));             \
    for (uint32_t r = 0; r < 14; r += 2) {                         \
        svwrite_hor_za32_f32_m(0, r, pg, svget4_f32(q0, 0));       \
        svwrite_hor_za32_f32_m(1, r, pg, svget4_f32(q0, 1));       \
        svwrite_hor_za32_f32_m(2, r, pg, svget4_f32(q0, 2));       \
        svwrite_hor_za32_f32_m(3, r, pg, svget4_f32(q0, 3));       \
        /* every component of q0 is consumed; refill it */         \
        q0 = LOAD(p4, (SRC) + (r + 2) * (STRIDE));                 \
        svwrite_hor_za32_f32_m(0, r + 1, pg, svget4_f32(q1, 0));   \
        svwrite_hor_za32_f32_m(1, r + 1, pg, svget4_f32(q1, 1));   \
        svwrite_hor_za32_f32_m(2, r + 1, pg, svget4_f32(q1, 2));   \
        svwrite_hor_za32_f32_m(3, r + 1, pg, svget4_f32(q1, 3));   \
        q1 = LOAD(p4, (SRC) + (r + 3) * (STRIDE));                 \
    }                                                              \
    /* DRAIN: rows 14 and 15 are already in q0/q1. No load of */   \
    /* rows 16/17 -- they do not exist in this 16-row panel. */    \
    svwrite_hor_za32_f32_m(0, 14, pg, svget4_f32(q0, 0));          \
    svwrite_hor_za32_f32_m(1, 14, pg, svget4_f32(q0, 1));          \
    svwrite_hor_za32_f32_m(2, 14, pg, svget4_f32(q0, 2));          \
    svwrite_hor_za32_f32_m(3, 14, pg, svget4_f32(q0, 3));          \
    svwrite_hor_za32_f32_m(0, 15, pg, svget4_f32(q1, 0));          \
    svwrite_hor_za32_f32_m(1, 15, pg, svget4_f32(q1, 1));          \
    svwrite_hor_za32_f32_m(2, 15, pg, svget4_f32(q1, 2));          \
    svwrite_hor_za32_f32_m(3, 15, pg, svget4_f32(q1, 3));          \
    /* ---- VERTICAL DRAIN: ZA -> Z -> packed_A ------------ */    \
    /* Reading tile t vertically is the transpose for free: */     \
    /* vertical slice c of tile t is A[m+0..15][kk+kp+16t+c], */   \
    /* which is exactly packed_A[(kp+16t+c)*16 + 0..15]. */        \
    /* Output group g = four vertical slices = 64 floats. */       \
    /* Groups 0-3 come from ZA0, 4-7 ZA1, 8-11 ZA2, 12-15 ZA3; */  \
    /* the pipeline is NOT restarted at a tile boundary. */        \
    float* const out = pA + kp * 16;                         \
    svfloat32x4_t s0 = FK_GROUP(0);                                \
    svfloat32x4_t s1 = FK_GROUP(1);                                \
    /* Static unroll: the tile operand of svread_ver_za32 must */  \
    /* be an immediate, so g cannot be a runtime variable. */      \
    FK_DRAIN(0)  FK_DRAIN(2)  FK_DRAIN(4)  FK_DRAIN(6)             \
    FK_DRAIN(8)  FK_DRAIN(10) FK_DRAIN(12)                         \
    /* DRAIN: s0 holds group 14 (ZA3 vertical 8..11), */           \
    /* s1 holds group 15 (ZA3 vertical 12..15). No further */      \
    /* extraction -- the two stores are back to back. */           \
    svst1_f32_x4(p4, out + 14 * 64, s0);                           \
    svst1_f32_x4(p4, out + 15 * 64, s1);                           \
} while (0)
#define FK_PACK_A_KP_CHUNK(SRC, STRIDE) FK_PACK_A_WITH(SRC, STRIDE, svld1_f32_x4)




// MICRO KERNEL 1x4-sym: SVL rows x 4*SVL cols using ZA accumulator.
// ZA_i = A x B_i  -- single A vec, 4 different B panels per k-step.
// K-unrolled by 4, software-pipelined as the A<->B mirror of 4x1.
//
// Per group of 4 k-steps:
//   1 A x4 load   (covers 4 k-steps' SVL-wide A vecs)
//   4 B x4 loads  (one per k-step, each = 4 B panels)
//   16 svmopa
//
// Schedule per 4 k-steps:
//   PROLOGUE: load A x4 (k+0..k+3), load B x4 (k+0)
//   group k+0: ZA0(a0,b0), ZA1(a0,b1), [load B(k+1)], ZA2(a0,b2), ZA3(a0,b3)
//   group k+1: ZA0(a1,b0), ZA1(a1,b1), [load B(k+2)], ZA2(a1,b2), ZA3(a1,b3)
//   group k+2: ZA0(a2,b0), ZA1(a2,b1), [load B(k+3)], ZA2(a2,b2), ZA3(a2,b3)
//   group k+3: ZA0(a3,b0), ZA1(a3,b1), [load next A x4], ZA2(a3,b2), ZA3(a3,b3)
//   end-of-iter: load next iter's first B x4
// Same-tile write gap: 4 svmopa slots + 1 load (matches 4x1).
// =========================================================================
__attribute__((noinline))
static void micro_kernel_1x4(const float* RESTRICT packed_A, const float* RESTRICT packed_B,
                      size_t K_curr) __arm_inout("za") __arm_streaming {
    const size_t SVL = (size_t)svcntsw();
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();
    const size_t GS_B = 4 * SVL; // B group stride per k-step

    const float* pA = packed_A;
    const float* pB = packed_B;

    const size_t K_main = (K_curr / 4) * 4;

    if (K_main >= 4) {
        // PROLOGUE: load first A x4 (covers k+0..k+3) and first B x4 (k+0)
        svfloat32x4_t a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
        svfloat32_t a0 = svget4_f32(a_x4, 0);
        svfloat32_t a1 = svget4_f32(a_x4, 1);
        svfloat32_t a2 = svget4_f32(a_x4, 2);
        svfloat32_t a3 = svget4_f32(a_x4, 3);

        svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;

        for (size_t k = 0; k < K_main - 4; k += 4) {
            // Extract current B panels (k-step k+0)
            svfloat32_t b0 = svget4_f32(b_x4, 0);
            svfloat32_t b1 = svget4_f32(b_x4, 1);
            svfloat32_t b2 = svget4_f32(b_x4, 2);
            svfloat32_t b3 = svget4_f32(b_x4, 3);

            // group k+0: ZA0, ZA1, [load B(k+1)], ZA2, ZA3
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            svmopa_za32_f32_m(2, pg, pg, a0, b2);
            svmopa_za32_f32_m(3, pg, pg, a0, b3);

            b0 = svget4_f32(b_x4, 0);
            b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2);
            b3 = svget4_f32(b_x4, 3);

            // group k+1: ZA0, ZA1, [load B(k+2)], ZA2, ZA3
            svmopa_za32_f32_m(0, pg, pg, a1, b0);
            svmopa_za32_f32_m(1, pg, pg, a1, b1);
            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            svmopa_za32_f32_m(2, pg, pg, a1, b2);
            svmopa_za32_f32_m(3, pg, pg, a1, b3);

            b0 = svget4_f32(b_x4, 0);
            b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2);
            b3 = svget4_f32(b_x4, 3);

            // group k+2: ZA0, ZA1, [load B(k+3)], ZA2, ZA3
            svmopa_za32_f32_m(0, pg, pg, a2, b0);
            svmopa_za32_f32_m(1, pg, pg, a2, b1);
            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            svmopa_za32_f32_m(2, pg, pg, a2, b2);
            svmopa_za32_f32_m(3, pg, pg, a2, b3);

            b0 = svget4_f32(b_x4, 0);
            b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2);
            b3 = svget4_f32(b_x4, 3);

            // group k+3: ZA0, ZA1, [load next A x4], ZA2, ZA3
            svmopa_za32_f32_m(0, pg, pg, a3, b0);
            svmopa_za32_f32_m(1, pg, pg, a3, b1);
            a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
            svmopa_za32_f32_m(2, pg, pg, a3, b2);
            svmopa_za32_f32_m(3, pg, pg, a3, b3);

            a0 = svget4_f32(a_x4, 0);
            a1 = svget4_f32(a_x4, 1);
            a2 = svget4_f32(a_x4, 2);
            a3 = svget4_f32(a_x4, 3);
            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B; // prefetch next iter's first B
        }

        // EPILOGUE: last group of 4 (no next prefetch)
        {
            svfloat32_t b0 = svget4_f32(b_x4, 0);
            svfloat32_t b1 = svget4_f32(b_x4, 1);
            svfloat32_t b2 = svget4_f32(b_x4, 2);
            svfloat32_t b3 = svget4_f32(b_x4, 3);

            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a0, b2);
            svmopa_za32_f32_m(3, pg, pg, a0, b3);

            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

            svmopa_za32_f32_m(0, pg, pg, a1, b0);
            svmopa_za32_f32_m(1, pg, pg, a1, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b2);
            svmopa_za32_f32_m(3, pg, pg, a1, b3);

            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

            svmopa_za32_f32_m(0, pg, pg, a2, b0);
            svmopa_za32_f32_m(1, pg, pg, a2, b1);
            svmopa_za32_f32_m(2, pg, pg, a2, b2);
            svmopa_za32_f32_m(3, pg, pg, a2, b3);

            b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
            b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

            svmopa_za32_f32_m(0, pg, pg, a3, b0);
            svmopa_za32_f32_m(1, pg, pg, a3, b1);
            svmopa_za32_f32_m(2, pg, pg, a3, b2);
            svmopa_za32_f32_m(3, pg, pg, a3, b3);
        }
    }

    // K TAIL: remaining 0-3 iterations, one at a time.
    // Mirror of 4x1 K-tail: 1 A x1 load + 1 B x4 load + 4 svmopa.
    for (size_t k = K_main; k < K_curr; k++) {
        svfloat32_t a = svld1_f32(pg, pA); pA += SVL;
        svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
        svmopa_za32_f32_m(0, pg, pg, a, svget4_f32(b_x4, 0));
        svmopa_za32_f32_m(1, pg, pg, a, svget4_f32(b_x4, 1));
        svmopa_za32_f32_m(2, pg, pg, a, svget4_f32(b_x4, 2));
        svmopa_za32_f32_m(3, pg, pg, a, svget4_f32(b_x4, 3));
    }

}

// ZA -> C writeback, lifted out of the micro-kernel.
//
// This OVERWRITES C rather than accumulating into it. That is sound here and
// not in 1x4-sym: with K innermost, each C tile is stored exactly once with
// the complete K sum, so there is nothing in C to preserve. Dropping the
// read-modify-write removes 64 loads and 64 adds per tile (4 KiB of reads).
//
// CONSEQUENCE: run_multiplication computes C = A*B, not C += A*B. The caller
// does NOT need to zero C first. This differs from the other MaxMulSK SME
// kernels, which all accumulate.
// Tiles stack horizontally: ZA_i -> C[0..SVL, i*SVL..(i+1)*SVL]
// =========================================================================
// v5 (2026-09-27): each ZA slice is stored straight to memory with ST1W
// (svst1_hor_za32), 4 x 64 B per C row, instead of 4 MOVAs into Z registers
// and one 256 B x4 store. Measured: writeback alone 110-118 ns -> 25-36
// ns per tile; zero + micro-kernel + writeback -34% at K=64, -14% at K=256,
// -2.7% at K=1024. Output is bit-identical (it is the same data, moved by a
// different instruction).
// Invariant: ZA tile t slice i holds C row i, columns 16t..16t+15 (SVL = 16
// fp32 lanes, checked by the driver); all 16 rows x 64 floats are writable.
__attribute__((noinline))
static void store_za(float* RESTRICT C, size_t wide_of_C) __arm_in("za") __arm_streaming {
    const svbool_t pg = svptrue_b32();
    for (uint32_t i = 0; i < 16; i++) {
        float* const row = C + i * wide_of_C;
        svst1_hor_za32(0, i, pg, row + 0);
        svst1_hor_za32(1, i, pg, row + 16);
        svst1_hor_za32(2, i, pg, row + 32);
        svst1_hor_za32(3, i, pg, row + 48);
    }
}

// Later K panels: C += ZA without MOVA (fixed v5 behaviour since 2026-09-27).
// svadd_za32_f32_vg1x4(s, z) adds z0..z3 to the ZA
// array vectors of the 4-vector group at index s. With SVL = 16 fp32 lanes the
// ZA array has 64 vectors and a 32-bit tile t slice i is array vector 4*i + t,
// so the group at s = 4*i + t is slices i, i+4, i+8, i+12 of tile t. ZA holds
// this K panel's product, so the result is C + (p0 + p1 + ...) as in v4 and C
// stays bit-identical to v4 (checked on every measured shape).
// Invariant: C points at a full 16x64 tile (row stride wide_of_C) and ZA holds
// this panel's finished product; afterwards ZA holds the tile's running sum.
__attribute__((noinline))
static void add_c_into_za(const float* RESTRICT C, size_t wide_of_C) __arm_inout("za") __arm_streaming {
    const svbool_t pg = svptrue_b32();
    for (uint32_t t = 0; t < 4; t++)
        for (uint32_t i = 0; i < 4; i++) {
            const float* const c = C + t * 16;
            const svfloat32x4_t z = svcreate4_f32(
                svld1_f32(pg, c + (i + 0) * wide_of_C), svld1_f32(pg, c + (i + 4) * wide_of_C),
                svld1_f32(pg, c + (i + 8) * wide_of_C), svld1_f32(pg, c + (i + 12) * wide_of_C));
            svadd_za32_f32_vg1x4(4 * i + t, z);
        }
}

// Pulls the next full C tile's 16 rows (256 B each, two 128 B lines) towards L2
// while this tile computes, so add_c_into_za does not wait on memory. Without it
// reading C at the tile's end cost 3-5% on multi-panel shapes.
COB_SME_INLINE void prefetch_c_tile(const float* C, size_t wide_of_C) __arm_streaming_compatible {
    for (size_t i = 0; i < 16; i++) {
        const float* row = C + i * wide_of_C;
        __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" :: "r"(row));
    }
}

// Edge tiles only: drain the full 16x64 accumulator into a dense scratch
// (row stride 64), from which the driver copies just the valid rows and
// columns. Same ST1W body as store_za.
__attribute__((noinline))
static void store_za_tile(float* RESTRICT scratch) __arm_in("za") __arm_streaming {
    store_za(scratch, 64);
}

#define FK_BSTEP()                                                             \
do {                                                                       \
    svst1_f32_x4(p4, bd_prev, bp);                                         \
    bp = svld1_f32_x4(p4, bs);                                             \
    bd_prev = bd; bleft--;                                                 \
    if (bleft) FK_BADVANCE();                                                         \
} while (0)

// Moves the B cursor (bs source, bd destination) to the next 64-float piece, in
// row order: panel index bi runs 0..npanels-1 across row k (source +64,
// destination +Kc*64 to the next panel slot), then wraps to row k+1 (source +N
// from the row start, destination +64 from the row's panel-0 slot). Each B row
// is therefore read as one contiguous Nc-float run (column order
// cost 16-26% once the B row stride reached the 16 KiB page).
#define FK_BADVANCE()                                                          \
do {                                                                       \
    if (++bi == npanels) { bi = 0; bsrc_row += N; bs = bsrc_row; bd_row += 64; bd = bd_row; } \
    else { bs += 64; bd += Kc * 64; }                                      \
    if (MAXMULSK_V51_PFB) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(bs + MAXMULSK_V51_PFB * N)); \
} while (0)

// Prefetch of the A rows' next chunk(s), issued next to the FILL loads.
#define FK_PFA_ROW(ROWPTR)                                                     \
do { if (MAXMULSK_V51_PFA) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"((ROWPTR) + MAXMULSK_V51_PFA * 64)); } while (0)

#define FK_SLOT(i)                                                             \
do { for (uint32_t q_ = quota[i]; q_ && bleft; q_--) FK_BSTEP(); } while (0)

#if MAXMULSK_V51_FILL
#define FK_FILL_SLOT(i) FK_SLOT(i)
#else
#define FK_FILL_SLOT(i) ((void)0)
#endif

// FK_PACK_A_KP_CHUNK with B slots: 0-6 after each FILL step, 7 after the FILL
// tail, 8-14 after each DRAIN step, 15 after the final stores. The A work is
// the same instruction sequence as the original macro. ZA is scratch only:
// every slice read in the DRAIN was written in this chunk's FILL, so nothing is
// live across chunks and no zeroing is needed.
#define FK_PACK_A_KP_CHUNK_FUSED(SRC, STRIDE)                                  \
do {                                                                       \
    svfloat32x4_t q0 = svld1_f32_x4(p4, (SRC) + 0 * (STRIDE));             \
    svfloat32x4_t q1 = svld1_f32_x4(p4, (SRC) + 1 * (STRIDE));             \
    for (uint32_t r = 0; r < 14; r += 2) {                                 \
        svwrite_hor_za32_f32_m(0, r, pg, svget4_f32(q0, 0));               \
        svwrite_hor_za32_f32_m(1, r, pg, svget4_f32(q0, 1));               \
        svwrite_hor_za32_f32_m(2, r, pg, svget4_f32(q0, 2));               \
        svwrite_hor_za32_f32_m(3, r, pg, svget4_f32(q0, 3));               \
        q0 = svld1_f32_x4(p4, (SRC) + (r + 2) * (STRIDE));                 \
        svwrite_hor_za32_f32_m(0, r + 1, pg, svget4_f32(q1, 0));           \
        svwrite_hor_za32_f32_m(1, r + 1, pg, svget4_f32(q1, 1));           \
        svwrite_hor_za32_f32_m(2, r + 1, pg, svget4_f32(q1, 2));           \
        svwrite_hor_za32_f32_m(3, r + 1, pg, svget4_f32(q1, 3));           \
        q1 = svld1_f32_x4(p4, (SRC) + (r + 3) * (STRIDE));                 \
        FK_PFA_ROW((SRC) + r * (STRIDE));                                  \
        FK_PFA_ROW((SRC) + (r + 1) * (STRIDE));                            \
        FK_FILL_SLOT(r / 2);                                               \
    }                                                                      \
    FK_PFA_ROW((SRC) + 14 * (STRIDE));                                     \
    FK_PFA_ROW((SRC) + 15 * (STRIDE));                                     \
    svwrite_hor_za32_f32_m(0, 14, pg, svget4_f32(q0, 0));                  \
    svwrite_hor_za32_f32_m(1, 14, pg, svget4_f32(q0, 1));                  \
    svwrite_hor_za32_f32_m(2, 14, pg, svget4_f32(q0, 2));                  \
    svwrite_hor_za32_f32_m(3, 14, pg, svget4_f32(q0, 3));                  \
    svwrite_hor_za32_f32_m(0, 15, pg, svget4_f32(q1, 0));                  \
    svwrite_hor_za32_f32_m(1, 15, pg, svget4_f32(q1, 1));                  \
    svwrite_hor_za32_f32_m(2, 15, pg, svget4_f32(q1, 2));                  \
    svwrite_hor_za32_f32_m(3, 15, pg, svget4_f32(q1, 3));                  \
    FK_FILL_SLOT(7);                                                       \
    float* const out = pA + kp * 16;                                       \
    svfloat32x4_t s0 = FK_GROUP(0);                                        \
    svfloat32x4_t s1 = FK_GROUP(1);                                        \
    FK_DRAIN(0)  FK_SLOT(8);  FK_DRAIN(2)  FK_SLOT(9);                     \
    FK_DRAIN(4)  FK_SLOT(10); FK_DRAIN(6)  FK_SLOT(11);                    \
    FK_DRAIN(8)  FK_SLOT(12); FK_DRAIN(10) FK_SLOT(13);                    \
    FK_DRAIN(12) FK_SLOT(14);                                              \
    svst1_f32_x4(p4, out + 14 * 64, s0);                                   \
    svst1_f32_x4(p4, out + 15 * 64, s1);                                   \
    FK_SLOT(15);                                                           \
} while (0)

// Edge A chunk (rows < 16 or kr < 64), verbatim from the original driver: a
// dense zero-filled 16x64 staging block packed with the same macro at stride 64.
// Zeroing uses predicated SVE stores, never memset, which would lower to
// __arm_sc_memset inside streaming code.
#define FK_PACK_A_EDGE_CHUNK()                                                 \
do {                                                                       \
    for (size_t r = 0; r < 16; r++) {                                      \
        const size_t have = (r < rows) ? kr : 0;                           \
        const float* srow = arow_base + (r < rows ? r : 0) * K + kp;       \
        float* drow = stage + r * 64;                                      \
        for (size_t j = 0; j < 64; j += SVL) {                             \
            const svbool_t pv = svwhilelt_b32_u64(j, have);                \
            svst1_f32(pg, drow + j, svld1_f32(pv, srow + (j < have ? j : 0)));              \
        }                                                                  \
    }                                                                      \
    FK_PACK_A_KP_CHUNK(stage, 64);                                         \
} while (0)

// Packs the Mc block starting at row mm into packed_A, one 16-row slot per
// (ir/16) at stride Kc_pad*16 -- the slot layout of the original driver.
// ZA is used as transpose scratch only (see the chunk macros).
COB_SME_INLINE
void pack_A_block(const float* A, size_t K, size_t mm, size_t mcl,
                  size_t kk, size_t kcl, size_t Kc_pad,
                  float* packed_A, float* stage) __arm_streaming __arm_inout("za") {
    const svbool_t  pg = svptrue_b32();
    const svcount_t p4 = svptrue_c32();
    const svfloat32_t zu = svundef_f32();
    const size_t SVL = (size_t)svcntsw();
    for (size_t ir = 0; ir < mcl; ir += 16) {
        float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
        const size_t rows = min_size(16, mcl - ir);
        const float* const arow_base = A + (mm + ir) * K + kk;
        for (size_t kp = 0; kp < kcl; kp += 64) {
            const size_t kr = min_size(64, kcl - kp);
            if (rows == 16 && kr == 64) {
                const float* const arow = arow_base + kp;
                FK_PACK_A_KP_CHUNK(arow, K);
            } else {
                FK_PACK_A_EDGE_CHUNK();
            }
        }
    }
}

// Packs the whole (kcl x ncl) B block at columns nn into packed_B AND the Mc
// block at row 0 into packed_A, with B rows spread over the slots of every
// FULL A chunk. Rows left over when the full chunks run out (or all of B,
// when there is no full chunk) are copied after the A work.
COB_SME_INLINE
void fuse_pack(const float* A, const float* B, size_t K, size_t N,
               size_t mcl, size_t nn, size_t ncl, size_t kk, size_t kcl,
               size_t Kc, size_t Kc_pad,
               float* packed_A, float* packed_B, float* stage) __arm_streaming __arm_inout("za") {
    const svbool_t  pg = svptrue_b32();
    const svcount_t p4 = svptrue_c32();
    const svfloat32_t zu = svundef_f32();
    const size_t SVL = (size_t)svcntsw();

    const size_t npanels = (ncl + 63) / 64;
    const size_t full_chunks = (mcl / 16) * (kcl / 64);
    const size_t brows = npanels * kcl;

    uint32_t quota[16] = {0};
    if (full_chunks && MAXMULSK_V51_FUSE) {
        const uint32_t R = (uint32_t)((brows + full_chunks - 1) / full_chunks);
        const uint32_t first = MAXMULSK_V51_FILL ? 0 : 8;
        const uint32_t nslots = 16 - first;
        for (uint32_t i = 0; i < nslots; i++)
            quota[first + i] = R / nslots + (i < R % nslots ? 1 : 0);
    }

    const float* bsrc_row = B + kk * N + nn;
    const float* bs = bsrc_row;
    float* bd_row = packed_B;
    float* bd = bd_row;
    float* bd_prev = bd;
    size_t bi = 0;
    size_t bleft = brows;
    // Prime the pipeline: load the first piece without storing anything.
    svfloat32x4_t bp = svld1_f32_x4(p4, bs);
    bd_prev = bd; bleft--;
    if (bleft) FK_BADVANCE();

    for (size_t ir = 0; ir < mcl; ir += 16) {
        float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
        const size_t rows = min_size(16, mcl - ir);
        const float* const arow_base = A + ir * K + kk;
        for (size_t kp = 0; kp < kcl; kp += 64) {
            const size_t kr = min_size(64, kcl - kp);
            if (rows == 16 && kr == 64) {
                const float* const arow = arow_base + kp;
                FK_PACK_A_KP_CHUNK_FUSED(arow, K);
            } else {
                FK_PACK_A_EDGE_CHUNK();
            }
        }
    }

    while (bleft) FK_BSTEP();
    svst1_f32_x4(p4, bd_prev, bp);
}

// A run of source rows to prefetch, walked in 128-byte lines. Invariant: the rows
// [base, base + rows*ld) with lines_per_row lines each lie inside the caller's A or B
// matrix (built from the same bounds the next pack will read); prfm never faults, but
// no address outside the matrix is ever formed.
typedef struct { const float* base; size_t ld, lines_per_row, total, next, per_tile; } PfCursor;
COB_SME_INLINE
void pf_set(PfCursor* c, const float* base, size_t ld, size_t rows, size_t row_floats, size_t tiles) __arm_streaming_compatible {
    c->base = base; c->ld = ld; c->lines_per_row = (row_floats + 31) / 32; c->total = rows * c->lines_per_row; c->next = 0;
    c->per_tile = tiles ? (c->total + tiles - 1) / tiles : c->total;
}
COB_SME_INLINE void pf_issue(PfCursor* c) __arm_streaming_compatible {
    for (size_t i = 0; i < c->per_tile && c->next < c->total; i++, c->next++) {
        const float* a = c->base + (c->next / c->lines_per_row) * c->ld + (c->next % c->lines_per_row) * 32;
        __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a));
    }
}

// Source of the A pack that follows the Mc block at row mm of (kk, nn): the next Mc block
// of the same (kk, nn), else the first A block of the next (kk, nn); nothing after the
// last. Rows / columns are clamped exactly as the packs clamp them.
COB_SME_INLINE
void pf_next_a(PfCursor* c, const float* A, size_t lda, size_t M, size_t K, size_t N, size_t Mc, size_t Kc, size_t Nc,
               size_t kk, size_t nn, size_t mm, size_t tiles) __arm_streaming_compatible {
    size_t r0, rows, k0;
    if (mm + Mc < M) { r0 = mm + Mc; rows = min_size(Mc, M - r0); k0 = kk; }
    else if (nn + Nc < N) { r0 = 0; rows = min_size(Mc, M); k0 = kk; }
    else if (kk + Kc < K) { r0 = 0; rows = min_size(Mc, M); k0 = kk + Kc; }
    else { c->total = 0; c->next = 0; return; }
    pf_set(c, A + r0 * lda + k0, lda, rows, min_size(Kc, K - k0), tiles);
}

static void cob_sme_packed_strip(const float* ap, const float* bp, size_t depth,
    float* c, size_t ldc, size_t rows, size_t cols, bool first)
    __arm_streaming __arm_inout("za");

// Packed Mc against Nc. A narrow final panel can split the reduction
// across ZA tiles. Full tiles retain the original arithmetic order.
COB_SME_INLINE
void compute_block(float* C, size_t N, size_t mm, size_t mcl,
                   size_t nn, size_t ncl, size_t kcl, bool first_k,
                   size_t Kc, size_t Kc_pad,
                   float* packed_A, float* packed_B, float* scratch,
                   PfCursor* pfa) __arm_streaming __arm_inout("za") {
    const size_t SVL = (size_t)svcntsw();
    for (size_t nr = 0; nr < ncl; nr += 64) {
        float* const pB = packed_B + (nr / 64) * (Kc * 64);
        for (size_t ir = 0; ir < mcl; ir += 16) {
            float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
            const size_t rows = min_size(16, mcl - ir);
            float* const dstC = C + (mm + ir) * N + (nn + nr);
            const size_t cols = min_size(64, ncl - nr);
            const bool full = rows == 16 && cols == 64;
            svzero_za();
            // Later K panels read the next tile's C at its end; start pulling it now.
            if (!first_k) {
                const size_t nir = ir + 16 < mcl ? ir + 16 : 0, nnr = ir + 16 < mcl ? nr : nr + 64;
                if (nnr < ncl && nir + 16 <= mcl && nnr + 64 <= ncl)
                    prefetch_c_tile(C + (mm + nir) * N + (nn + nnr), N);
            }
            pf_issue(pfa);
            if (cols <= 32) {
                cob_sme_packed_strip(pA, pB, kcl, dstC, N, rows, cols, first_k);
                continue;
            }
            micro_kernel_1x4(pA, pB, kcl);

            if (full) {
                if (!first_k) add_c_into_za(dstC, N);
                store_za(dstC, N);
            } else {
                store_za_tile(scratch);
                for (size_t r = 0; r < rows; r++) {
                    const float* sr = scratch + r * 64;
                    float* cr = dstC + r * N;
                    for (size_t j = 0; j < cols; j += SVL) {
                        const svbool_t pv = svwhilelt_b32_u64(j, cols);
                        svfloat32_t v = svld1_f32(pv, sr + j);
                        if (!first_k) v = svadd_f32_m(pv, v, svld1_f32(pv, cr + j));
                        svst1_f32(pv, cr + j, v);
                    }
                }
            }
        }
    }
}

// One streaming region for the whole GEMM. The mm = 0 round is peeled out of
// the Mc loop so the fused pack needs no branch: it runs exactly once per
// (kk, nn), where both a fresh B block and a fresh A block are needed.
__arm_locally_streaming __arm_new("za")
__attribute__((noinline))
static bool run_streaming(const float* A, const float* B, float* C,
                          size_t M, size_t K, size_t N, size_t lda, size_t ldb, size_t ldc,
                          float* packed_A, float* packed_B,
                          float* stage, float* scratch,
                          size_t Kc, size_t Nc, size_t Mc) {
    if ((size_t)svcntsw() != 16) return false;
    const size_t Kc_pad = ((Kc + 63) / 64) * 64;

    PfCursor pfa = {0};

    for (size_t kk = 0; kk < K; kk += Kc) {
        const size_t kcl = min_size(Kc, K - kk);
        const bool first_k = (kk == 0);
        for (size_t nn = 0; nn < N; nn += Nc) {
            const size_t ncl = min_size(Nc, N - nn);

            const size_t mcl0 = min_size(Mc, M);

            const size_t full_cols = ncl / 64 * 64;
            if (full_cols) {
                fuse_pack(A, B, lda, ldb, mcl0, nn, full_cols, kk, kcl, Kc,
                    Kc_pad, packed_A, packed_B, stage);
            } else {
                pack_A_block(A, lda, 0, mcl0, kk, kcl, Kc_pad, packed_A, stage);
            }
            if (full_cols != ncl) {
                /* Zero inactive lanes of the last 64-column panel without
                   reading beyond the caller's row, including the last row. */
                const svcount_t live = svwhilelt_c32_u64(0, ncl - full_cols, 4);
                const float* tail = B + kk * ldb + nn + full_cols;
                float* panel = packed_B + full_cols * Kc;
                for (size_t p = 0; p < kcl; ++p) {
                    svst1_f32_x4(svptrue_c32(), panel + p * 64,
                        svld1_f32_x4(live, tail + p * ldb));
                }
            }
            pf_next_a(&pfa, A, lda, M, K, N, Mc, Kc, Nc, kk, nn, 0, ((mcl0 + 15) / 16) * ((ncl + 63) / 64));
            compute_block(C, ldc, 0, mcl0, nn, ncl, kcl, first_k, Kc, Kc_pad, packed_A, packed_B, scratch, &pfa);

            for (size_t mm = Mc; mm < M; mm += Mc) {
                const size_t mcl = min_size(Mc, M - mm);
                pack_A_block(A, lda, mm, mcl, kk, kcl, Kc_pad, packed_A, stage);
                pf_next_a(&pfa, A, lda, M, K, N, Mc, Kc, Nc, kk, nn, mm, ((mcl + 15) / 16) * ((ncl + 63) / 64));
                compute_block(C, ldc, mm, mcl, nn, ncl, kcl, first_k, Kc, Kc_pad, packed_A, packed_B, scratch, &pfa);
            }
        }
    }
    return true;
}


/* The dispatcher verifies SME availability and a 16-lane streaming vector
   length. Full 64-column B panels avoid reading outside strided quadrants. */
static int cob_sgemm_sme_packed(size_t row_block, int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    const size_t mc = min_size(row_block, ((size_t)m + 15) / 16 * 16);
    const size_t nc = min_size(1024, (size_t)n);
    const size_t kc = min_size(1024, (size_t)k);
    const size_t packed_a_count = mc * ((kc + 63) / 64 * 64);
    const size_t packed_b_count = ((nc + 63) / 64 * 64) * kc;
    const size_t tile_count = 16 * 64;
    float* packed_a = aligned_alloc(64,
        (packed_a_count + packed_b_count + 2 * tile_count) * sizeof(float));
    if (!packed_a) return 0;
    float* packed_b = packed_a + packed_a_count;
    float* stage = packed_b + packed_b_count;
    float* scratch = stage + tile_count;
    const int ok = run_streaming(a, b, c, m, k, n, lda, ldb, ldc,
        packed_a, packed_b, stage, scratch, kc, nc, mc);
    free(packed_a);
    return ok;
}

int cob_sgemm_strassen_sme_leaf(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    return cob_sgemm_sme_packed(64, m, n, k, a, lda, b, ldb, c, ldc);
}

/* The vector kernel broadcasts each group of four A coefficients over as
   many as 1024 contiguous columns of B. Accumulate in ZA before combining
   with the previous depth slab. */
COB_SME_INLINE void cob_sme_vector_tile(int rows, int groups, int columns, int k, const float *a,
                                        int lda, const float *b, int ldb, float *c, int ldc,
                                        int first, int prime) __arm_streaming __arm_inout("za")
{
    const svcount_t full = svptrue_c32();
    const svcount_t last = svwhilelt_c32_u64(64u * (groups - 1), (unsigned)columns, 4);
    /* For a single row up to 512 columns, use a second bank for odd
       depths. A 1024-column tile needs all 16 groups for its outputs. */
    svzero_za();
    const svbool_t lanes = svptrue_b32();
    int p = 0;
    const int lookahead = rows == 1 ? 8 : 4;
    for (; k - p >= 4; p += 4) {
        if (prime && p + lookahead + 3 < k && (columns == groups * 64 || rows == 1)) {
            for (int q = 0; q < 4; ++q) {
                const float *next = b + (size_t)(p + lookahead + q) * ldb;
                for (int x = 0; x < (rows == 1 ? columns : groups * 64); x += 32)
                    __asm__ volatile("prfm pldl2keep, [%0]" : : "r"(next + x));
            }
        }
        const svfloat32_t left0 = svld1rq_f32(lanes, a + p);
        const svfloat32_t left1 = rows >= 2 ? svld1rq_f32(lanes, a + lda + p) : left0;
        const svfloat32_t left2 = rows >= 3 ? svld1rq_f32(lanes, a + 2 * (size_t)lda + p) : left0;
        const svfloat32_t left3 = rows >= 4 ? svld1rq_f32(lanes, a + 3 * (size_t)lda + p) : left0;
        const svfloat32_t left4 = rows >= 5 ? svld1rq_f32(lanes, a + 4 * (size_t)lda + p) : left0;
        const svfloat32_t left5 = rows >= 6 ? svld1rq_f32(lanes, a + 5 * (size_t)lda + p) : left0;
        const svfloat32_t left6 = rows >= 7 ? svld1rq_f32(lanes, a + 6 * (size_t)lda + p) : left0;
        const svfloat32_t left7 = rows >= 8 ? svld1rq_f32(lanes, a + 7 * (size_t)lda + p) : left0;
        /* The indexed FMA requires a literal lane number. */
#define COB_SME_VECTOR_STEP(lane)                                                                  \
    do {                                                                                           \
        for (int g = 0; g < groups; ++g) {                                                         \
            const svcount_t mask = g + 1 == groups ? last : full;                                  \
            const float *bp = b + (size_t)(p + lane) * ldb + 64 * g;                               \
            const svfloat32x4_t right = prime ? svldnt1_f32_x4(mask, bp) : svld1_f32_x4(mask, bp); \
            const int offset = rows == 1 && groups <= 8 && ((lane) & 1) ? groups : 0;              \
            svmla_lane_za32_f32_vg1x4(offset + g, right, left0, lane);                             \
            if (rows >= 2) {                                                                       \
                svmla_lane_za32_f32_vg1x4(groups + g, right, left1, lane);                         \
            }                                                                                      \
            if (rows >= 3) {                                                                       \
                svmla_lane_za32_f32_vg1x4(2 * groups + g, right, left2, lane);                     \
            }                                                                                      \
            if (rows >= 4) {                                                                       \
                svmla_lane_za32_f32_vg1x4(3 * groups + g, right, left3, lane);                     \
            }                                                                                      \
            if (rows >= 5) svmla_lane_za32_f32_vg1x4(4 * groups + g, right, left4, lane);          \
            if (rows >= 6) svmla_lane_za32_f32_vg1x4(5 * groups + g, right, left5, lane);          \
            if (rows >= 7) svmla_lane_za32_f32_vg1x4(6 * groups + g, right, left6, lane);          \
            if (rows >= 8) svmla_lane_za32_f32_vg1x4(7 * groups + g, right, left7, lane);          \
        }                                                                                          \
    } while (0)
        COB_SME_VECTOR_STEP(0);
        COB_SME_VECTOR_STEP(1);
        COB_SME_VECTOR_STEP(2);
        COB_SME_VECTOR_STEP(3);
#undef COB_SME_VECTOR_STEP
    }
    for (; p < k; ++p) {
        for (int g = 0; g < groups; ++g) {
            const svcount_t mask = g + 1 == groups ? last : full;
            const svfloat32x4_t right = svld1_f32_x4(mask, b + (size_t)p * ldb + 64 * g);
            for (int i = 0; i < rows; ++i) {
                const svfloat32_t left = svdup_n_f32(a[(size_t)i * lda + p]);
                svmla_single_za32_f32_vg1x4(i * groups + g, right, left);
            }
        }
    }
    for (int i = 0; i < rows; ++i) {
        for (int g = 0; g < groups; ++g) {
            const svcount_t mask = g + 1 == groups ? last : full;
            svfloat32x4_t result = svread_za32_f32_vg1x4(i * groups + g);
            if (rows == 1 && groups <= 8) {
                const svfloat32x4_t odd = svread_za32_f32_vg1x4(groups + g);
#define COB_SUM(q) svadd_f32_x(lanes, svget4_f32(result, q), svget4_f32(odd, q))
                result = svcreate4_f32(COB_SUM(0), COB_SUM(1), COB_SUM(2), COB_SUM(3));
#undef COB_SUM
            }
            float *out = c + (size_t)i * ldc + 64 * g;
            if (!first) {
                const svfloat32x4_t old = svld1_f32_x4(mask, out);
#define COB_SUM(q) svadd_f32_x(lanes, svget4_f32(result, q), svget4_f32(old, q))
                result = svcreate4_f32(COB_SUM(0), COB_SUM(1), COB_SUM(2), COB_SUM(3));
#undef COB_SUM
            }
            svst1_f32_x4(mask, out, result);
        }
    }
}

/* The largest vector tile holds sixteen 64-column groups. A partial
   tile uses just enough groups to visit every B row once. Share this
   code between matrix-vector calls and one-row tails of larger tiles. */
__attribute__((noinline)) static void cob_sme_vector_row(int n, int k, const float *a, int lda,
                                                         const float *b, int ldb, float *c,
                                                         int ldc, int chunk)
    __arm_streaming __arm_inout("za")
{
    const int prime = (size_t)n * k >= 14 * 1024 * 1024 / sizeof(float);
    /* Keep at most 128 terms in each bank of a full tile. With up
       to eight output groups, odd and even terms have separate banks. */
    if (!chunk) chunk = n <= 512 ? 256 : 128;
    for (int p = 0; p < k;) {
        const int count = k - p < chunk ? k - p : chunk;
        int j = 0;
        for (; n - j >= 1024; j += 1024) {
            cob_sme_vector_tile(1, 16, 1024, count, a + p, lda, b + (size_t)p * ldb + j, ldb, c + j,
                                ldc, p == 0, prime);
        }
        const int width = n - j;
        /* The group count must be constant in the indexed ZA operations. */
#define COB_END_TILE(groups)                                                                       \
    case groups:                                                                                   \
        cob_sme_vector_tile(1, groups, width, count, a + p, lda, b + (size_t)p * ldb + j, ldb,     \
                            c + j, ldc, p == 0, prime);                                            \
        break
        switch ((width + 63) / 64) {
        case 0:
            break;
            COB_END_TILE(1);
            COB_END_TILE(2);
            COB_END_TILE(3);
            COB_END_TILE(4);
            COB_END_TILE(5);
            COB_END_TILE(6);
            COB_END_TILE(7);
            COB_END_TILE(8);
            COB_END_TILE(9);
            COB_END_TILE(10);
            COB_END_TILE(11);
            COB_END_TILE(12);
            COB_END_TILE(13);
            COB_END_TILE(14);
            COB_END_TILE(15);
            COB_END_TILE(16);
        }
#undef COB_END_TILE
        p += count;
    }
}

COB_SME_INLINE void cob_sme_vector_rows(int rows, int n, int k, const float *a, int lda,
                                        const float *b, int ldb, float *c,
                                        int ldc, int chunk) __arm_streaming __arm_inout("za")
{
    /* Read B once for the entire row group. Use streaming loads and
       prefetch once its footprint approaches the shared cache size. */
    const int prime = (size_t)n * k >= (size_t)3 * 1024 * 1024;
    if (!chunk) chunk = 256;
    for (int p = 0; p < k;) {
        const int count = k - p < chunk ? k - p : chunk;
        int j = 0;
        if (rows <= 2) {
            for (; n - j >= 512; j += 512) {
                cob_sme_vector_tile(rows, 8, 512, count, a + p, lda, b + (size_t)p * ldb + j, ldb,
                                    c + j, ldc, p == 0, prime);
            }
        }
        if (rows <= 4) {
            for (; n - j >= 256; j += 256) {
                cob_sme_vector_tile(rows, 4, 256, count, a + p, lda, b + (size_t)p * ldb + j, ldb,
                                    c + j, ldc, p == 0, prime);
            }
        }
        for (; n - j >= 128; j += 128) {
            cob_sme_vector_tile(rows, 2, 128, count, a + p, lda, b + (size_t)p * ldb + j, ldb,
                                c + j, ldc, p == 0, prime);
        }
        for (; j < n;) {
            const int width = n - j < 64 ? n - j : 64;
            cob_sme_vector_tile(rows, 1, width, count, a + p, lda, b + (size_t)p * ldb + j, ldb,
                                c + j, ldc, p == 0, prime);
            j += width;
        }
        p += count;
    }
}

/* Reorient up to sixteen A rows inside ZA and pad its unused rows with zeros.
   Each four consecutive packed K vectors can then be loaded in one instruction. */
COB_SME_INLINE void cob_sme_pack_short_a(int m, int count, const float *a, int lda,
                                         float *dst) __arm_streaming __arm_inout("za")
{
    const svbool_t full = svptrue_b32();
    for (int p = 0; p < count;) {
        const int width = count - p < 16 ? count - p : 16;
        const svbool_t cols = svwhilelt_b32_s32(0, width);
        svzero_za();
        for (int i = 0; i < m; ++i) {
            svld1_hor_za32(0, i, cols, a + (size_t)i * lda + p);
        }
        for (int t = 0; t < width; ++t) {
            svst1_ver_za32(0, t, full, dst + (size_t)(p + t) * 16);
        }
        p += width;
    }
}

/* Preserve one FMA chain per output on the right edge. Each call
   has a constant band count. The final one or two bands also need
   fewer loads. Skip the prefetch at this edge. */
COB_SME_INLINE void cob_sme_short_step(svfloat32_t av, const float *row, svcount_t columns,
                                       int width, unsigned bands,
                                       bool prime) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    if (bands == 1) {
        svmopa_za32_f32_m(0, all, all, av, svld1_f32(svwhilelt_b32_s32(0, width), row));
    } else if (bands == 2) {
        const svfloat32x2_t bv = svld1_f32_x2(svwhilelt_c32_u64(0, width, 2), row);
        svmopa_za32_f32_m(0, all, all, av, svget2_f32(bv, 0));
        svmopa_za32_f32_m(1, all, all, av, svget2_f32(bv, 1));
    } else {
        const svfloat32x4_t bv = prime ? svldnt1_f32_x4(columns, row) : svld1_f32_x4(columns, row);
        svmopa_za32_f32_m(0, all, all, av, svget4_f32(bv, 0));
        svmopa_za32_f32_m(1, all, all, av, svget4_f32(bv, 1));
        svmopa_za32_f32_m(2, all, all, av, svget4_f32(bv, 2));
        if (bands == 4) svmopa_za32_f32_m(3, all, all, av, svget4_f32(bv, 3));
    }
}

COB_SME_INLINE void cob_sme_short_k_core(int count, const float *packed, const float *b, int stride,
                                         svcount_t columns, int width, unsigned bands,
                                         const float *next) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t all4 = svptrue_c32();
    int p = 0;
#pragma clang loop unroll(disable)
    for (; count - p >= 4; p += 4) {
        if (next) {
            /* B is consumed once. Fetch two 128-byte cache lines for each
               depth position in a later 64-column tile. */
#pragma clang loop unroll(full)
            for (int t = 0; t < 4; t++) {
                const float *x = next + (size_t)(p + t) * stride;
                __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" ::"r"(x));
            }
        }
        svfloat32x4_t a4 = svld1_f32_x4(all4, packed + (size_t)p * 16);
#define COB_SME_SHORT_K_STEP(kk)                                                                   \
    do {                                                                                           \
        const float *addr = b + (size_t)(p + kk) * stride;                                         \
        cob_sme_short_step(svget4_f32(a4, kk), addr, columns, width, bands, next != NULL);          \
    } while (0)
        COB_SME_SHORT_K_STEP(0);
        COB_SME_SHORT_K_STEP(1);
        COB_SME_SHORT_K_STEP(2);
        COB_SME_SHORT_K_STEP(3);
#undef COB_SME_SHORT_K_STEP
    }
    for (; p < count; ++p) {
        svfloat32_t av = svld1_f32(all, packed + (size_t)p * 16);
        cob_sme_short_step(av, b + (size_t)p * stride, columns, width, bands, false);
    }
}

COB_SME_INLINE void cob_sme_short_k_tile(int count, const float *packed, const float *b, int stride,
                                         svcount_t columns) __arm_streaming __arm_inout("za")
{
    cob_sme_short_k_core(count, packed, b, stride, columns, 64, 4, NULL);
}

COB_SME_INLINE void cob_sme_write_short_c(int m, int n, float *c, int ldc,
                                          int first) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * ldc;
#define COB_SME_SHORT_TRANSFER(tile)                                                               \
    do {                                                                                           \
        if (n > 16 * tile) {                                                                       \
            svbool_t pred = n >= 16 * (tile + 1) ? all : svwhilelt_b32_s32(16 * tile, n);          \
            if (first) {                                                                           \
                svst1_hor_za32(tile, i, pred, row + 16 * tile);                                    \
            } else {                                                                               \
                float *out = row + 16 * tile;                                                      \
                svfloat32_t x = svread_hor_za32_f32_m(svdup_f32(0), pred, tile, i);                \
                svst1_f32(pred, out, svadd_f32_x(pred, x, svld1_f32(pred, out)));                  \
            }                                                                                      \
        }                                                                                          \
    } while (0)
        COB_SME_SHORT_TRANSFER(0);
        COB_SME_SHORT_TRANSFER(1);
        COB_SME_SHORT_TRANSFER(2);
        COB_SME_SHORT_TRANSFER(3);
#undef COB_SME_SHORT_TRANSFER
    }
}

/* Add the previous complete rows in groups of four equally spaced
   slices. The last rows are inactive and will never be stored. */
COB_SME_INLINE void cob_sme_add_short_c(int m, int width, float *c, size_t stride,
                                        int first) __arm_streaming __arm_inout("za")
{
    if (m < 4 || width < 64) {
        cob_sme_write_short_c(m, width, c, (int)stride, first);
        return;
    }
    const svbool_t all = svptrue_b32();
    if (!first) {
        for (int i = 0; i < 4; i++) {
            const float *p0 = c + i * stride;
            const float *p1 = i + 4 < m ? p0 + 4 * stride : p0;
            const float *p2 = i + 8 < m ? p0 + 8 * stride : p0;
            const float *p3 = i + 12 < m ? p0 + 12 * stride : p0;
#pragma clang loop unroll(full)
            for (int t = 0; t < 4; t++) {
                svfloat32x4_t add =
                    svcreate4_f32(svld1_f32(all, p0 + t * 16), svld1_f32(all, p1 + t * 16),
                                  svld1_f32(all, p2 + t * 16), svld1_f32(all, p3 + t * 16));
                svadd_za32_f32_vg1x4(4 * i + t, add);
            }
        }
    }
    for (int i = 0; i < m; i++) {
        float *row = c + i * stride;
        svst1_hor_za32(0, i, all, row);
        svst1_hor_za32(1, i, all, row + 16);
        svst1_hor_za32(2, i, all, row + 32);
        svst1_hor_za32(3, i, all, row + 48);
    }
}

COB_SME_INLINE void cob_sme_pack_short_first(size_t m, size_t depth, const float *a, size_t lda,
                                             const float *b, size_t ldb,
                                             float *packed) __arm_streaming __arm_inout("za");

/* Pack only the short operand. Accumulate depth panels separately
   before adding them to C, so very long products avoid a single chain. */
COB_SME_INLINE void cob_sme_transposed_short_rows(int m, int n, int k, const float *a, int lda,
                                                  const float *b, int ldb, float *c, int ldc,
                                                  int prime, int panel_depth)
    __arm_streaming __arm_inout("za")
{
    // Bound the transpose to 32 KiB, including when a small-stack thread calls us.
    enum { max_panel = 512 };
    if (!panel_depth)
        panel_depth = prime ? (n >= 1024 && ldb % 2048 == 0 ? 128 : 256) : max_panel;
    const size_t gap = n < 1024 ? 64 : 192;
    _Alignas(64) float packed_a[max_panel * 16];
    for (size_t p = 0; p < (size_t)k; p += panel_depth) {
        const int depth = (int)min_size(panel_depth, k - p);
        size_t start = 0;
        if (m >= 8 && n > 64 && n <= 512) {
            cob_sme_pack_short_first(m, depth, a + p, lda, b + p * ldb, ldb, packed_a);
            cob_sme_add_short_c(m, 64, c, ldc, p == 0);
            start = 64;
        } else {
            cob_sme_pack_short_a(m, depth, a + p, lda, packed_a);
        }
        for (size_t j = start; j < (size_t)n; j += 64) {
            const int width = (int)min_size(64, n - j);
            const svcount_t mask = svwhilelt_c32_u64(0, width, 4);
            svzero_za();
            const float *here = b + p * ldb + j;
            if (width <= 48) {
                if (width <= 16)
                    cob_sme_short_k_core(depth, packed_a, here, ldb, mask, width, 1, NULL);
                else if (width <= 32)
                    cob_sme_short_k_core(depth, packed_a, here, ldb, mask, width, 2, NULL);
                else
                    cob_sme_short_k_core(depth, packed_a, here, ldb, mask, width, 3, NULL);
                cob_sme_write_short_c(m, width, c + j, ldc, p == 0);
            } else if (prime) {
                /* Bring a later complete B tile into L2. Near the end
                   advance into the next panel only if all rows exist. */
                const float *next = b + p * ldb;
                if (j + gap + 64 <= (size_t)n)
                    next += j + gap;
                else if (p + panel_depth + depth <= (size_t)k)
                    next += (size_t)panel_depth * ldb +
                            (n < 128 ? 0 : j + gap - ((size_t)n / 64) * 64);
                cob_sme_short_k_core(depth, packed_a, here, ldb, mask, width, 4, next);
                cob_sme_add_short_c(m, width, c + j, ldc, p == 0);
            } else {
                cob_sme_short_k_tile(depth, packed_a, here, ldb, mask);
                cob_sme_write_short_c(m, width, c + j, ldc, p == 0);
            }
        }
    }
}

/* A positive depth caps every FMA chain, including the final
   incomplete tile. Zero requests the ordinary cache-based split. */
__arm_new("za") __arm_locally_streaming __attribute__((visibility("hidden"))) int
cob_sme_few_wide(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                 float *c, int ldc, int depth)
{
    if (svcntsw() != 16 || m < 1 || m > 16 || depth < 0 || depth > 256) {
        return 0;
    }
    /* Read B once for the full group. Prefetch near the L2 capacity.
       For five or six rows, the vector kernel remains competitive when
       the input stride is a multiple of 512 and the panel exceeds L2. */
    const size_t size = (size_t)n * k;
    const int prime = m >= 5 &&
                      (depth || (n >= 192 && size >= 3 * 1024 * 1024 &&
                                 (m >= 7 || size < 4 * 1024 * 1024 || n < 1024 || ldb % 512)));
    if (prime || m > 8 || (m > 4 && size < 4 * 1024 * 1024)) {
        cob_sme_transposed_short_rows(m, n, k, a, lda, b, ldb, c, ldc, prime, depth);
    } else if (m == 1) {
        cob_sme_vector_row(n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 2) {
        cob_sme_vector_rows(2, n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 3) {
        cob_sme_vector_rows(3, n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 4) {
        cob_sme_vector_rows(4, n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 5) {
        cob_sme_vector_rows(5, n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 6) {
        cob_sme_vector_rows(6, n, k, a, lda, b, ldb, c, ldc, depth);
    } else if (m == 7) {
        cob_sme_vector_rows(7, n, k, a, lda, b, ldb, c, ldc, depth);
    } else {
        cob_sme_vector_rows(8, n, k, a, lda, b, ldb, c, ldc, depth);
    }
    return 1;
}

#include "../../src/cob_sme_plan.h"
#include "../../src/cob_sme_dots.inc"

/* Each half-product uses 16-row tiles and 64-element K steps. Each operand is
   either one quadrant or the elementwise sum/difference of two quadrants.
   Combine while loading the native leaf's packed representation. */
#include <stddef.h>

COB_SME_INLINE svfloat32x4_t load_four(const float* src, ptrdiff_t delta, int sign, svcount_t p4)
    __arm_streaming
{
    const svbool_t pg = svptrue_b32();
    const svfloat32x4_t first = svld1_f32_x4(p4, src);
    if (!sign) return first;
    const svfloat32x4_t second = svld1_f32_x4(p4, src + delta);
#define LINEAR_LANE(i) (sign > 0 ? \
    svadd_f32_x(pg, svget4_f32(first, i), svget4_f32(second, i)) : \
    svsub_f32_x(pg, svget4_f32(first, i), svget4_f32(second, i)))
    return svcreate4_f32(LINEAR_LANE(0), LINEAR_LANE(1), LINEAR_LANE(2), LINEAR_LANE(3));
#undef LINEAR_LANE
}

COB_SME_INLINE void fused_pack_a(const float* src, ptrdiff_t delta, int sign,
    size_t ld, size_t rows, size_t kk, size_t klen, size_t kc, float* packed)
    __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t p4 = svptrue_c32();
    const svfloat32_t zu = svundef_f32();
    for (size_t i = 0; i + 16 <= rows; i += 16) {
        float* const pA = packed + i * kc;
        const float* row = src + i * ld + kk;
        for (size_t kp = 0; kp < klen; kp += 64) {
            const svcount_t live = klen - kp >= 64 ? p4 : svwhilelt_c32_u64(0, klen - kp, 4);
#define LINEAR_LOAD(pred, ptr) load_four((ptr), delta, sign, live)
            FK_PACK_A_WITH(row + kp, ld, LINEAR_LOAD);
#undef LINEAR_LOAD
        }
    }
    if (rows % 16) {
        /* Only the last row tile needs padding. Materialize valid rows
           before the transpose so no source address crosses the quadrant. */
        _Alignas(64) float stage[16*64];
        const size_t i = rows / 16 * 16;
        float* const pA = packed + i*kc;
        const svfloat32_t z = svdup_f32(0);
        const svfloat32x4_t zero = svcreate4_f32(z, z, z, z);
        for (size_t r = rows-i; r < 16; ++r)
            svst1_f32_x4(p4, stage + r*64, zero);
        for (size_t kp = 0; kp < klen; kp += 64) {
            const svcount_t live = svwhilelt_c32_u64(0, klen - kp, 4);
            for (size_t r = 0; r < rows-i; ++r) {
                const float* row = src + (i+r)*ld + kk + kp;
                svst1_f32_x4(p4, stage + r*64, load_four(row, delta, sign, live));
            }
            FK_PACK_A_KP_CHUNK(stage, 64);
        }
    }
}

COB_SME_INLINE void fused_pack_b(const float* src, ptrdiff_t delta, int sign, size_t ld,
    size_t jj, size_t nn, size_t kk, size_t klen, size_t kc, float* packed) __arm_streaming
{
    const svcount_t p4 = svptrue_c32();
    for (size_t p = 0; p < klen; ++p) {
        const float* row = src + (kk + p) * ld + jj;
        float* panel = packed + p * 64;
        for (size_t j = 0; j < nn; j += 64) {
            const svcount_t live = nn-j>=64 ? p4 : svwhilelt_c32_u64(0, nn-j, 4);
            svst1_f32_x4(p4, panel, load_four(row + j, delta, sign, live));
            if (j + 64 < nn) panel += kc * 64;
        }
    }
}

/* Move four independent source rows into ZA in one instruction. Reading four
   columns back as a vector group writes 64 packed floats with a single store. */
COB_SME_INLINE void
cob_rect_pack16(const float *a, int lda, float *packed) __arm_streaming __arm_inout("za")
{
    const svbool_t full = svptrue_b32();
#pragma clang loop unroll(full)
    for (int row = 0; row < 16; row += 4) {
        const float *src = a + (size_t)row * lda;
        svfloat32x4_t group = svcreate4_f32(svld1_f32(full, src), svld1_f32(full, src + lda),
                                            svld1_f32(full, src + 2 * (size_t)lda),
                                            svld1_f32(full, src + 3 * (size_t)lda));
        svwrite_hor_za32_f32_vg4(0, row, group);
    }
#pragma clang loop unroll(full)
    for (int col = 0; col < 16; col += 4)
        svst1_f32_x4(svptrue_c32(), packed + 16 * col, svread_ver_za32_f32_vg4(0, col));
}
/* Pack four K slices together in each 16-row A panel. A compact 16-column B
   then supplies all four K steps with a single four-vector load. */
COB_SME_INLINE void
cob_rect_pack(int panel_rows, int k, const float *a, int lda,
              float *packed) __arm_streaming __arm_inout("za")
{
    for (int row = 0; row < panel_rows; row += 16)
        for (int p = 0; p < k; p += 16)
            cob_rect_pack16(a + (size_t)row * lda + p, lda, packed + (size_t)row * k + 16 * p);
}
COB_SME_INLINE void
cob_rect_tile(int panel_rows, int k, const float *packed, const float *b, int ldb, float *c,
              int ldc) __arm_streaming __arm_inout("za")
{
    const svbool_t full = svptrue_b32();
    const svcount_t four = svptrue_c32();
    svzero_za();
    for (int p = 0; p < k; p += 4) {
        const float *a = packed + 16 * p;
        const float *r = b + (size_t)p * ldb;
        svfloat32x4_t b4 = ldb == 16 ? svld1_f32_x4(four, r)
                                     : svcreate4_f32(svld1_f32(full, r), svld1_f32(full, r + ldb),
                                                     svld1_f32(full, r + 2 * (size_t)ldb),
                                                     svld1_f32(full, r + 3 * (size_t)ldb));
        svfloat32x4_t a0 = svld1_f32_x4(four, a);
        svfloat32x4_t a1 = panel_rows >= 32 ? svld1_f32_x4(four, a + 16 * k) : a0;
        svfloat32x4_t a2 = panel_rows >= 48 ? svld1_f32_x4(four, a + 32 * k) : a0;
        svfloat32x4_t a3 = panel_rows == 64 ? svld1_f32_x4(four, a + 48 * k) : a0;
#define COB_RECT_STEP(I)                                                                           \
    do {                                                                                           \
        svfloat32_t y = svget4_f32(b4, I);                                                         \
        svmopa_za32_f32_m(0, full, full, svget4_f32(a0, I), y);                                    \
        if (panel_rows >= 32) svmopa_za32_f32_m(1, full, full, svget4_f32(a1, I), y);              \
        if (panel_rows >= 48) svmopa_za32_f32_m(2, full, full, svget4_f32(a2, I), y);              \
        if (panel_rows == 64) svmopa_za32_f32_m(3, full, full, svget4_f32(a3, I), y);              \
    } while (0)
        COB_RECT_STEP(0);
        COB_RECT_STEP(1);
        COB_RECT_STEP(2);
        COB_RECT_STEP(3);
#undef COB_RECT_STEP
    }
    for (int row = 0; row < 16; ++row) {
        float *dst = c + (size_t)row * ldc;
        svst1_hor_za32(0, row, full, dst);
        if (panel_rows >= 32) svst1_hor_za32(1, row, full, dst + 16 * (size_t)ldc);
        if (panel_rows >= 48) svst1_hor_za32(2, row, full, dst + 32 * (size_t)ldc);
        if (panel_rows == 64) svst1_hor_za32(3, row, full, dst + 48 * (size_t)ldc);
    }
}

COB_SME_INLINE void cob_sme_stream_store(float *c, size_t ldc) __arm_streaming __arm_in("za");

COB_SME_INLINE void cob_rect_band(int h, int n, int k, const float *a, int lda, const float *b,
                                  int ldb, float *c, int ldc,
                                  float *packed) __arm_streaming __arm_inout("za")
{
    cob_rect_pack(h, k, a, lda, packed);
    int j = 0;
    for (; j + 64 <= n; j += 64) {
        for (int i = 0; i < h; i += 16) {
            svzero_za();
            cob_sme_short_k_tile(k, packed + i * k, b + j, ldb, svptrue_c32());
            cob_sme_stream_store(c + (size_t)i * ldc + j, ldc);
        }
    }
    for (; j < n; j += 16) cob_rect_tile(h, k, packed, b + j, ldb, c + j, ldc);
}

COB_SME_INLINE void cob_rect_grid(int m, int n, int k, const float *a, int lda, const float *b,
                                  int ldb, float *c, int ldc) __arm_streaming __arm_inout("za")
{
    _Alignas(64) float packed[64 * 128];
    int i = 0;
    for (; i + 64 <= m; i += 64)
        cob_rect_band(64, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc, packed);
    if (i < m) {
        const float *left = a + (size_t)i * lda;
        float *out = c + (size_t)i * ldc;
        switch (m - i) {
        case 48:
            cob_rect_band(48, n, k, left, lda, b, ldb, out, ldc, packed);
            break;
        case 32:
            cob_rect_band(32, n, k, left, lda, b, ldb, out, ldc, packed);
            break;
        case 16:
            cob_rect_band(16, n, k, left, lda, b, ldb, out, ldc, packed);
            break;
        }
    }
}

__arm_new("za") __arm_locally_streaming
    __attribute__((noinline)) static int cob_rect_entry(int m, int n, int k, const float *a,
                                                        int lda, const float *b, int ldb, float *c,
                                                        int ldc)
{
    if (svcntsw() != 16 || k > 128) return 0;
    cob_rect_grid(m, n, k, a, lda, b, ldb, c, ldc);
    return 1;
}

/* Keep twelve depth slices in Z registers, or eight with compact
   32-column rows to make room for the paired loads of B. The remaining
   slices of the at-most-48-deep product fit on the stack. */
COB_SME_INLINE void
cob_small_input(int m, int rem, const float *a, int lda)
    __arm_streaming __arm_inout("za")
{
    const svbool_t pk = svwhilelt_b32_s32(0, rem);
#define FILL_FOUR(TILE, ROW, SRC) do { \
    const float *base_ = (SRC); \
    svfloat32x4_t z = svcreate4_f32(svld1_f32(pk,base_),svld1_f32(pk,base_+lda), \
        svld1_f32(pk,base_+2*(size_t)lda),svld1_f32(pk,base_+3*(size_t)lda)); \
    svwrite_hor_za32_f32_vg4(TILE,ROW,z); \
} while (0)
#pragma clang loop unroll(full)
    for (int i=0;i<16;i+=4) FILL_FOUR(0,i,a+(size_t)i*lda);
    int i=0;
    for (; i+4<=m-16; i+=4) FILL_FOUR(1,i,a+(size_t)(16+i)*lda);
    for (;i<m-16;++i) svld1_hor_za32(1,i,pk,a+(size_t)(16+i)*lda);
#undef FILL_FOUR
}

COB_SME_INLINE void cob_store_pair(float *dst, size_t ldc, svfloat32x4_t lo,
                                   svfloat32x4_t hi) __arm_streaming
{
    const svcount_t all = svptrue_c32();
    svst1_f32_x4(
        all, dst + 0 * ldc,
        svcreate4_f32(svget4_f32(lo, 0), svget4_f32(hi, 0), svget4_f32(lo, 1), svget4_f32(hi, 1)));
    svst1_f32_x4(
        all, dst + 2 * ldc,
        svcreate4_f32(svget4_f32(lo, 2), svget4_f32(hi, 2), svget4_f32(lo, 3), svget4_f32(hi, 3)));
}

COB_SME_INLINE void cob_small_compute(int m, int n, int k, const float *a, int lda, const float *b,
                                      int ldb, float *c, int ldc,
                                      int packed, float *work) __arm_streaming __arm_inout("za")
{
    const svbool_t full = svptrue_b32();
    const svcount_t group = svptrue_c32();
    const svbool_t rows = svwhilelt_b32_s32(0, m - 16), cols = svwhilelt_b32_s32(0, n - 16);
    const int keep = packed ? 8 : 12;
    float *upper = work, *lower = work + (k <= 32 ? 32 : 40) * 16;
    for (int p = 16; p < k; p += 16) {
        int rem = k - p < 16 ? k - p : 16;
        cob_small_input(m, rem, a + p, lda);
        for (int j = 0; j < rem; j += 4) {
            svst1_f32_x4(group, upper + 16 * (p + j - keep), svread_ver_za32_f32_vg4(0, j));
            svst1_f32_x4(group, lower + 16 * (p + j - keep), svread_ver_za32_f32_vg4(1, j));
        }
    }
    cob_small_input(m, 16, a, lda);
#pragma clang loop unroll(full)
    for (int j = keep; j < 16; j += 4) {
        svst1_f32_x4(group, upper + 16 * (j - keep), svread_ver_za32_f32_vg4(0, j));
        svst1_f32_x4(group, lower + 16 * (j - keep), svread_ver_za32_f32_vg4(1, j));
    }
    svfloat32x4_t u0 = svread_ver_za32_f32_vg4(0, 0), d0 = svread_ver_za32_f32_vg4(1, 0);
    svfloat32x4_t u4 = svread_ver_za32_f32_vg4(0, 4), d4 = svread_ver_za32_f32_vg4(1, 4);
    svfloat32x4_t u8 = svread_ver_za32_f32_vg4(0, 8), d8 = svread_ver_za32_f32_vg4(1, 8);
    svzero_za();
#define PRODUCT(P, U, D)                                                                           \
    do {                                                                                           \
        const float *rhs_ = b + (size_t)(P) * ldb;                                                 \
        svfloat32_t lo_ = svld1_f32(full, rhs_), hi_ = svld1_f32(cols, rhs_ + 16);                 \
        svmopa_za32_f32_m(0, full, full, U, lo_);                                                  \
        svmopa_za32_f32_m(1, full, cols, U, hi_);                                                  \
        svmopa_za32_f32_m(2, rows, full, D, lo_);                                                  \
        svmopa_za32_f32_m(3, rows, cols, D, hi_);                                                  \
    } while (0)
#define PRD(T, I, L, H)                                                                            \
    do {                                                                                           \
        svmopa_za32_f32_m(0, full, full, svget4_f32(u_, I), svget4_f32(T, L));                     \
        svmopa_za32_f32_m(1, full, full, svget4_f32(u_, I), svget4_f32(T, H));                     \
        svmopa_za32_f32_m(2, full, full, svget4_f32(d_, I), svget4_f32(T, L));                     \
        svmopa_za32_f32_m(3, full, full, svget4_f32(d_, I), svget4_f32(T, H));                     \
    } while (0)
#define FOUR(P, U, D)                                                                              \
    do {                                                                                           \
        if (packed) {                                                                              \
            const svfloat32x4_t u_ = (U), d_ = (D);                                                \
            const svfloat32x4_t y_ = svld1_f32_x4(group, b + (P) * 32);                            \
            const svfloat32x4_t z_ = svld1_f32_x4(group, b + (P) * 32 + 64);                       \
            PRD(y_, 0, 0, 1);                                                                      \
            PRD(y_, 1, 2, 3);                                                                      \
            PRD(z_, 2, 0, 1);                                                                      \
            PRD(z_, 3, 2, 3);                                                                      \
        } else {                                                                                   \
            PRODUCT(P, svget4_f32(U, 0), svget4_f32(D, 0));                                        \
            PRODUCT(P + 1, svget4_f32(U, 1), svget4_f32(D, 1));                                    \
            PRODUCT(P + 2, svget4_f32(U, 2), svget4_f32(D, 2));                                    \
            PRODUCT(P + 3, svget4_f32(U, 3), svget4_f32(D, 3));                                    \
        }                                                                                          \
    } while (0)
    FOUR(0, u0, d0);
    FOUR(4, u4, d4);
    if (keep >= 12) {
        FOUR(8, u8, d8);
    }
    int p = keep;
#pragma clang loop unroll_count(2)
    for (; p + 4 <= k; p += 4) {
        svfloat32x4_t u = svld1_f32_x4(group, upper + 16 * (p - keep));
        svfloat32x4_t d = svld1_f32_x4(group, lower + 16 * (p - keep));
        FOUR(p, u, d);
    }
    for (; p < k; ++p) {
        svfloat32_t u = svld1_f32(full, upper + 16 * (p - keep)),
                    d = svld1_f32(full, lower + 16 * (p - keep));
        PRODUCT(p, u, d);
    }
#undef PRD
#undef FOUR
#undef PRODUCT
    if (packed) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 16; r += 4) {
            cob_store_pair(c + (size_t)r * ldc, ldc, svread_hor_za32_f32_vg4(0, r),
                           svread_hor_za32_f32_vg4(1, r));
            cob_store_pair(c + (size_t)(r + 16) * ldc, ldc, svread_hor_za32_f32_vg4(2, r),
                           svread_hor_za32_f32_vg4(3, r));
        }
        return;
    }
    for (int r = 0; r < 16; ++r) {
        svst1_hor_za32(0, r, full, c + (size_t)r * ldc);
        svst1_hor_za32(1, r, cols, c + (size_t)r * ldc + 16);
    }
    for (int r = 0; r < m - 16; ++r) {
        svst1_hor_za32(2, r, full, c + (size_t)(r + 16) * ldc);
        svst1_hor_za32(3, r, cols, c + (size_t)(r + 16) * ldc + 16);
    }
}

__arm_new("za") __arm_locally_streaming static int cob_small_entry(int m, int n, int k,
                                                                   const float *a, int lda,
                                                                   const float *b, int ldb,
                                                                   float *c, int ldc)
{
    if (svcntsw() != 16) return 0;
    _Alignas(64) float work[2 * 40 * 16];
    if (m == 32 && n == 32 && ldb == 32 && ldc == 32) {
        /* A full square tile has enough room in the non-overlapping
           output to transpose A before the first result is stored. */
        if (k == 32)
            cob_small_compute(32, 32, 32, a, lda, b, 32, c, 32, 1, c);
        else
            cob_small_compute(32, 32, k, a, lda, b, 32, c, 32, 1, work);
    } else if (m == 32 && n == 32 && k == 32)
        cob_small_compute(32, 32, 32, a, lda, b, ldb, c, ldc, 0, work);
    else
        cob_small_compute(m, n, k, a, lda, b, ldb, c, ldc, 0, work);
    return 1;
}

/* Keep up to three horizontal output tiles in ZA0..2. ZA3 transposes one
   16x16 input panel, and four adjacent A columns leave ZA together. */
COB_SME_INLINE void
cob_edge_a(int rows, int depth, const float *a, int lda)
    __arm_streaming __arm_inout("za")
{
    svbool_t depth_mask = svwhilelt_b32_s32(0,depth);
    int i = 0;
    for (; i + 4 <= rows; i += 4) {
        const float *r = a + (size_t)i * lda;
        svfloat32x4_t x = svcreate4_f32(svld1_f32(depth_mask,r),
            svld1_f32(depth_mask,r+lda), svld1_f32(depth_mask,r+2*(size_t)lda),
            svld1_f32(depth_mask,r+3*(size_t)lda));
        svwrite_hor_za32_f32_vg4(3,i,x);
    }
    for (; i < rows; ++i) svld1_hor_za32(3,i,depth_mask,a+(size_t)i*lda);
}

COB_SME_INLINE void cob_edge_dot(int bands, int full_pair, svbool_t last, svfloat32_t left,
                                 const float *right) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    if (bands == 1) {
        svmopa_za32_f32_m(0, all, last, left, svld1_f32(last, right));
        return;
    }
    svfloat32_t r0, r1;
    if (full_pair) {
        svfloat32x2_t pair=svld1_f32_x2(svptrue_c32(),right);
        r0=svget2_f32(pair,0); r1=svget2_f32(pair,1);
    } else {
        r0=svld1_f32(all,right); r1=svld1_f32(last,right+16);
    }
    svmopa_za32_f32_m(0,all,all,left,r0);
    svmopa_za32_f32_m(1,all,full_pair?all:last,left,r1);
    if (bands==3) svmopa_za32_f32_m(2,all,last,left,svld1_f32(last,right+32));
}

COB_SME_INLINE void
cob_edge_panel(int bands, int rows, int n, int k, const float *a, int lda,
               const float *b,int ldb,float *c,int ldc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all=svptrue_b32(),last=svwhilelt_b32_s32(0,n-16*(bands-1));
    const int full_pair=(bands==3);
    svzero_za();
    for(int p=0;p<k;p+=16) {
        int depth=k-p<16?k-p:16;
        cob_edge_a(rows,depth,a+p,lda);
        int j=0;
        for(;j+4<=depth;j+=4) {
            svfloat32x4_t x=svread_ver_za32_f32_vg4(3,j);
            const float *r=b+(size_t)(p+j)*ldb;
            cob_edge_dot(bands,full_pair,last,svget4_f32(x,0),r);
            cob_edge_dot(bands,full_pair,last,svget4_f32(x,1),r+ldb);
            cob_edge_dot(bands,full_pair,last,svget4_f32(x,2),r+2*(size_t)ldb);
            cob_edge_dot(bands,full_pair,last,svget4_f32(x,3),r+3*(size_t)ldb);
        }
        for(;j<depth;++j) {
            svfloat32_t x=svread_ver_za32_f32_m(svundef_f32(),all,3,j);
            cob_edge_dot(bands,full_pair,last,x,b+(size_t)(p+j)*ldb);
        }
    }
    for (int i = 0; i < rows; ++i) {
        float *r = c + (size_t)i * ldc;
        svst1_hor_za32(0, i, bands == 1 ? last : all, r);
        if (bands > 1) svst1_hor_za32(1, i, full_pair ? all : last, r + 16);
        if (bands == 3) svst1_hor_za32(2, i, last, r + 32);
    }
}

COB_SME_INLINE void cob_edge_shape(int bands, int m, int n, int k, const float *a, int lda,
                                   const float *b, int ldb, float *c,
                                   int ldc) __arm_streaming __arm_inout("za")
{
    int i = 0;
    for (; i + 16 <= m; i += 16)
        cob_edge_panel(bands, 16, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
    if (i < m)
        cob_edge_panel(bands, m - i, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc,
                       ldc);
}

__arm_new("za") __arm_locally_streaming static int cob_edge_entry(int m, int n, int k,
                                                                  const float *a, int lda,
                                                                  const float *b, int ldb, float *c,
                                                                  int ldc)
{
    if (svcntsw() != 16) return 0;
    if (n <= 16)
        cob_edge_shape(1, m, n, k, a, lda, b, ldb, c, ldc);
    else if (n <= 32)
        cob_edge_shape(2, m, n, k, a, lda, b, ldb, c, ldc);
    else
        cob_edge_shape(3, m, n, k, a, lda, b, ldb, c, ldc);
    return 1;
}


int cob_sgemm_sme_tiny(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                       float *c, int ldc)
{
    switch (cob_sme_compact_plan(m, n, k)) {
    case COB_COMPACT_EDGE: return cob_edge_entry(m, n, k, a, lda, b, ldb, c, ldc);
    case COB_COMPACT_RECT: return cob_rect_entry(m, n, k, a, lda, b, ldb, c, ldc);
    case COB_COMPACT_SMALL: return cob_small_entry(m, n, k, a, lda, b, ldb, c, ldc);
    case COB_COMPACT_NONE: return 0;
    }
    return 0;
}

/* Stream one 64-column B panel through the first row tile. Keeping its packed
   copy in the cache lets every subsequent A panel use the existing SME kernel. */
COB_SME_INLINE void
cob_wide_first(int k, const float *ap, const float *b, int ldb, svcount_t cols,
               float *bp, bool full) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t all = svptrue_c32();
    svzero_za();
    int p = 0;
#define COB_WIDE_STEP(lhs, depth)                                                      \
    do {                                                                               \
        svfloat32x4_t rhs = svld1_f32_x4(cols, b + (size_t)(depth) * ldb);               \
        svst1_f32_x4(all, bp + (size_t)(depth) * 64, rhs);                              \
        svmopa_za32_f32_m(0, pg, pg, lhs, svget4_f32(rhs, 0));                         \
        svmopa_za32_f32_m(1, pg, pg, lhs, svget4_f32(rhs, 1));                         \
        svmopa_za32_f32_m(2, pg, pg, lhs, svget4_f32(rhs, 2));                         \
        svmopa_za32_f32_m(3, pg, pg, lhs, svget4_f32(rhs, 3));                         \
    } while (0)
    for (; p + 4 <= k; p += 4) {
        /* Cover the latency of strided reads while packing a full tile.
           Keep both hints within an actual row, even with guarded strides. */
        if (full && k > 192 && p + 19 < k) {
            for (int x = 0; x < 4; ++x) {
                const float *row = b + (size_t)(p + 16 + x) * ldb;
                __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" ::"r"(row));
            }
        }
        svfloat32x4_t av = svld1_f32_x4(all, ap + (size_t)p * 16);
        COB_WIDE_STEP(svget4_f32(av, 0), p);
        COB_WIDE_STEP(svget4_f32(av, 1), p + 1);
        COB_WIDE_STEP(svget4_f32(av, 2), p + 2);
        COB_WIDE_STEP(svget4_f32(av, 3), p + 3);
    }
    for (; p < k; ++p) {
        svfloat32_t av = svld1_f32(pg, ap + (size_t)p * 16);
        COB_WIDE_STEP(av, p);
    }
#undef COB_WIDE_STEP
}

#if defined(COB_ENABLE_APPLE_MEDIUM_WIDE) && COB_ENABLE_APPLE_MEDIUM_WIDE
/* With few rows and a short reduction, re-reading B directly costs less
   than packing it. This path also supports independent row strides. */
__arm_locally_streaming __arm_new("za") static int
cob_sme_direct_columns(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                       float *c, int ldc, float *packed_a, size_t depth)
{
    if (svcntsw() != 16) return 0;
    _Alignas(64) float stage[16 * 64];
    pack_A_block(a, lda, 0, m, 0, k, depth, packed_a, stage);

    for (int col = 0; col < n; col += 64) {
        const int width = n - col < 64 ? n - col : 64;
        for (int row = 0; row < m; row += 16) {
            const int height = m - row < 16 ? m - row : 16;
            const float *left = packed_a + row * depth;
            float *dst = c + (size_t)row * ldc + col;
            svzero_za();
            if (width == 64)
                cob_sme_short_k_tile(k, left, b + col, ldb, svptrue_c32());
            else
                cob_sme_short_k_tile(k, left, b + col, ldb, svwhilelt_c32_u64(0, (unsigned)width, 4));
            if (width == 64 && height == 16) store_za(dst, ldc);
            else cob_sme_write_short_c(height, width, dst, ldc, 1);
        }
    }
    return 1;
}

__arm_locally_streaming __arm_new("za") static int
cob_wide_run(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
             float *c, int ldc, float *ap, size_t depth, float *bp)
{
    if (svcntsw() != 16) return 0;
    _Alignas(64) float stage[16 * 64];
    pack_A_block(a, lda, 0, m, 0, k, depth, ap, stage);
    for (int j = 0; j < n; j += 64) {
        const int width = n - j < 64 ? n - j : 64;
        if (width == 64)
            cob_wide_first(k, ap, b + j, ldb, svptrue_c32(), bp, true);
        else
            cob_wide_first(k, ap, b + j, ldb, svwhilelt_c32_u64(0, (unsigned)width, 4), bp, false);
        if (width == 64) store_za(c + j, ldc);
        else cob_sme_write_short_c(16, width, c + j, ldc, 1);
        for (int i = 16; i < m; i += 16) {
            const int height = m - i < 16 ? m - i : 16;
            float *dst = c + (size_t)i * ldc + j;
            svzero_za();
            micro_kernel_1x4(ap + i * depth, bp, k);
            if (width == 64 && height == 16) store_za(dst, ldc);
            else cob_sme_write_short_c(height, width, dst, ldc, 1);
        }
    }
    return 1;
}

int cob_sgemm_sme_medium_wide(int m, int n, int k, const float *a, int lda,
                             const float *b, int ldb, float *c, int ldc)
{
    const size_t depth = ((size_t)k + 63) & ~(size_t)63;
    const size_t rows = ((size_t)m + 15) & ~(size_t)15;
    const size_t a_size = rows * depth;
    const int direct_b = m <= 32 && lda == k && ldb == n && ldc == n;
    const size_t b_size = direct_b ? 0 : (size_t)k * 64;
    float *packed = aligned_alloc(64, (a_size + b_size) * sizeof(*packed));
    if (!packed) return 0;
    const int done = direct_b
        ? cob_sme_direct_columns(m, n, k, a, lda, b, ldb, c, ldc, packed, depth)
        : cob_wide_run(m, n, k, a, lda, b, ldb, c, ldc, packed, depth, packed + a_size);
    free(packed);
    return done;
}
#endif

#include "../../src/cob_sme_pipeline.inc"
#include "../../src/cob_sme_strassen.inc"
#include "../../src/cob_sme_wide.inc"
#include "../../src/cob_sme_fixed.inc"
#include "../../src/cob_sme_gram.inc"
#include "../../src/cob_sme_reuse.inc"

int cob_sgemm_sme_few_rows(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                           float *c, int ldc)
{
    /* A single panel of B never reuses a stored transpose. For two
       to four rows the vector path still wins on short, wide dots. */
    if (m >= 2 && m <= 16 && n >= 2 && n <= 64 && k >= 1 && (m >= 5 || n <= 32 || k >= 128))
        return cob_sme_narrow(m, n, k, a, lda, b, ldb, c, ldc, 512);
    return cob_sme_few_wide(m, n, k, a, lda, b, ldb, c, ldc, 0);
}

int cob_sgemm_sme_classical(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, int max_depth)
{
    switch (cob_sme_classical_plan(m, n, k, ldb, max_depth)) {
    case COB_SME_RESIDENT:
        return cob_sme_resident_b(m, n, k, a, lda, b, ldb, c, ldc, max_depth);
    case COB_SME_NARROW:
        /* After screening, an ordinary dot tile can use 4096 terms
           because each chain sums one in 64. Preserve shorter limits. */
        if (cob_sme_column_dots(m, n, k, ldb, ldc) &&
            cob_sme_few_columns(m, n, k, a, lda, b, c, max_depth == 2048 ? 4096 : max_depth))
            return 1;
        return cob_sme_narrow(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    case COB_SME_DIRECT:
        return cob_sme_direct_rows(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    case COB_SME_COLUMNS:
        return cob_sme_stream_columns(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    case COB_SME_ROWS:
        return cob_sme_stream_rows(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    case COB_SME_PACKED:
        return cob_sgemm_sme_packed(256, m, n, k, a, lda, b, ldb, c, ldc);
    }
    return 0;
}
