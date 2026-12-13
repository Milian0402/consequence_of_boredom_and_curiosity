// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ulaş Sertan KEMEÇ
// Adapted in November 2026 from MaxMulSK v5.1,
// https://github.com/UlasSertan/MaxMulSK/blob/7473af234eeaa79061bcc693acca77ad8a4e9c75/sme/v5/sme-1x4-fusedpack-v51.cpp
// COB changes: C11 entry point for strided Strassen half-products, fixed
// blocking, predicated partial B panels, packed Strassen sums and overlapped
// operand packing in src/cob_sme_pipeline.inc. See LICENSE and NOTICE in this directory.

#include <arm_sme.h>
#include <arm_sve.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#define RESTRICT restrict
#define MAXMULSK_V51_FILL 0
#define MAXMULSK_V51_FUSE 1
#define MAXMULSK_V51_PFA 1
#define MAXMULSK_V51_PFB 0

__attribute__((always_inline)) static inline size_t min_size(size_t a, size_t b)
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
__attribute__((always_inline)) static inline void prefetch_c_tile(const float* C, size_t wide_of_C) __arm_streaming_compatible {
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
__attribute__((always_inline)) static inline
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
__attribute__((always_inline)) static inline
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
__attribute__((always_inline)) static inline
void pf_set(PfCursor* c, const float* base, size_t ld, size_t rows, size_t row_floats, size_t tiles) __arm_streaming_compatible {
    c->base = base; c->ld = ld; c->lines_per_row = (row_floats + 31) / 32; c->total = rows * c->lines_per_row; c->next = 0;
    c->per_tile = tiles ? (c->total + tiles - 1) / tiles : c->total;
}
__attribute__((always_inline)) static inline void pf_issue(PfCursor* c) __arm_streaming_compatible {
    for (size_t i = 0; i < c->per_tile && c->next < c->total; i++, c->next++) {
        const float* a = c->base + (c->next / c->lines_per_row) * c->ld + (c->next % c->lines_per_row) * 32;
        __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a));
    }
}

// Source of the A pack that follows the Mc block at row mm of (kk, nn): the next Mc block
// of the same (kk, nn), else the first A block of the next (kk, nn); nothing after the
// last. Rows / columns are clamped exactly as the packs clamp them.
__attribute__((always_inline)) static inline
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
__attribute__((always_inline)) static inline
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
   many as 256 contiguous columns of B and keeps results in ZA across K. */
__attribute__((always_inline))
static inline void cob_sme_vector_tile(int rows, int groups, int columns, int k,
    const float* a, int lda, const float* b, int ldb, float* c, int ldc, int first)
    __arm_streaming __arm_inout("za")
{
    const svcount_t full = svptrue_c32();
    const svcount_t last = svwhilelt_c32_u64(64u * (groups - 1), (unsigned)columns, 4);
    /* One row can afford a second group of accumulators for the odd
       depths. This removes the dependency between consecutive FMAs. */
    if (first || rows == 1) svzero_za();
    if (!first) {
        for (int i = 0; i < rows; ++i) {
            for (int g = 0; g < groups; ++g) {
                const svcount_t mask = g + 1 == groups ? last : full;
                const float* row = c + (size_t)i * ldc + 64 * g;
                svwrite_za32_f32_vg1x4(i * groups + g, svld1_f32_x4(mask, row));
            }
        }
    }

    const svbool_t lanes = svptrue_b32();
    int p = 0;
    for (; k - p >= 4; p += 4) {
        const svfloat32_t left0 = svld1rq_f32(lanes, a + p);
        const svfloat32_t left1 = rows >= 2 ? svld1rq_f32(lanes, a + lda + p) : left0;
        const svfloat32_t left2 = rows >= 3 ? svld1rq_f32(lanes, a + 2 * (size_t)lda + p) : left0;
        const svfloat32_t left3 = rows >= 4 ? svld1rq_f32(lanes, a + 3 * (size_t)lda + p) : left0;
        /* The indexed FMA requires a literal lane number. */
#define COB_SME_VECTOR_STEP(lane) do { \
    for (int g = 0; g < groups; ++g) { \
        const svcount_t mask = g + 1 == groups ? last : full; \
        const float* bp = b + (size_t)(p + lane) * ldb + 64 * g; \
        const svfloat32x4_t right = svld1_f32_x4(mask, bp); \
        const int offset = rows == 1 && ((lane) & 1) ? groups : 0; \
        svmla_lane_za32_f32_vg1x4(offset + g, right, left0, lane); \
        if (rows >= 2) { \
            svmla_lane_za32_f32_vg1x4(groups + g, right, left1, lane); \
        } \
        if (rows >= 3) { \
            svmla_lane_za32_f32_vg1x4(2 * groups + g, right, left2, lane); \
        } \
        if (rows >= 4) { \
            svmla_lane_za32_f32_vg1x4(3 * groups + g, right, left3, lane); \
        } \
    } \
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
            if (rows == 1) {
                const svfloat32x4_t odd = svread_za32_f32_vg1x4(groups + g);
#define COB_SUM(q) svadd_f32_x(lanes, svget4_f32(result, q), svget4_f32(odd, q))
                result = svcreate4_f32(COB_SUM(0), COB_SUM(1), COB_SUM(2), COB_SUM(3));
#undef COB_SUM
            }
            svst1_f32_x4(mask, c + (size_t)i * ldc + 64 * g, result);
        }
    }
}

__attribute__((always_inline))
static inline void cob_sme_vector_rows(int rows, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
    __arm_streaming __arm_inout("za")
{
    for (int p = 0; p < k;) {
        const int chunk = rows == 1 ? 256 : 128;
        const int count = k - p < chunk ? k - p : chunk;
        int j = 0;
        for (; n - j >= 256; j += 256) {
            cob_sme_vector_tile(rows, 4, 256, count, a + p, lda,
                b + (size_t)p * ldb + j, ldb, c + j, ldc, p == 0);
        }
        if (rows == 1 && n - j > 64) {
            const int width = n - j;
            if (width > 192)
                cob_sme_vector_tile(1, 4, width, count, a+p, lda, b+(size_t)p*ldb+j, ldb, c+j, ldc, p==0);
            else if (width > 128)
                cob_sme_vector_tile(1, 3, width, count, a+p, lda, b+(size_t)p*ldb+j, ldb, c+j, ldc, p==0);
            else
                cob_sme_vector_tile(1, 2, width, count, a+p, lda, b+(size_t)p*ldb+j, ldb, c+j, ldc, p==0);
            j = n;
        }
        for (; j < n;) {
            const int width = n - j < 64 ? n - j : 64;
            cob_sme_vector_tile(rows, 1, width, count, a + p, lda,
                b + (size_t)p * ldb + j, ldb, c + j, ldc, p == 0);
            j += width;
        }
        p += count;
    }
}

/* One group of K rows of B is walked in increasing output-column order.
   Pack only the short left operand, keeping B in the caller's layout. */
__attribute__((always_inline))
static inline void cob_sme_outer_rows(int m, int n, int k, const float *a, int lda,
                        const float *b, int ldb, float *c, int ldc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t full = svptrue_b32();
    const svcount_t four_vectors = svptrue_c32();
    const svbool_t rows = svwhilelt_b32_s32(0, m);
    enum { k_panel = 96 };
    _Alignas(64) float pack[k_panel][16];
    for (int kb = 0; kb < k;) {
        const int count = k - kb < k_panel ? k - kb : k_panel;
        for (int p = 0; p < count; ++p) {
            for (int i = 0; i < m; ++i) {
                pack[p][i] = a[(size_t)i * lda + kb + p];
            }
        }

        const int main_cols = n / 64 * 64;
        int j = 0;
        for (; j < main_cols; j += 64) {
            if (kb == 0) {
                svzero_za();
            } else {
                for (int i = 0; i < m; ++i) {
                    const float *row = c + (size_t)i * ldc + j;
                    svld1_hor_za32(0, i, full, row);
                    svld1_hor_za32(1, i, full, row + 16);
                    svld1_hor_za32(2, i, full, row + 32);
                    svld1_hor_za32(3, i, full, row + 48);
                }
            }
            for (int p = 0; p < count; ++p) {
                const svfloat32_t lhs = svld1_f32(rows, pack[p]);
                const svfloat32x4_t rhs = svld1_f32_x4(four_vectors, b + (size_t)(kb + p) * ldb + j);
                svmopa_za32_f32_m(0, rows, full, lhs, svget4_f32(rhs, 0));
                svmopa_za32_f32_m(1, rows, full, lhs, svget4_f32(rhs, 1));
                svmopa_za32_f32_m(2, rows, full, lhs, svget4_f32(rhs, 2));
                svmopa_za32_f32_m(3, rows, full, lhs, svget4_f32(rhs, 3));
            }
            for (int i = 0; i < m; ++i) {
                float *row = c + (size_t)i * ldc + j;
                svst1_hor_za32(0, i, full, row);
                svst1_hor_za32(1, i, full, row + 16);
                svst1_hor_za32(2, i, full, row + 32);
                svst1_hor_za32(3, i, full, row + 48);
            }
        }
        for (; j < n;) {
            const int width = n - j < 16 ? n - j : 16;
            const svbool_t cols = svwhilelt_b32_s32(0, width);
            if (kb == 0) {
                svzero_za();
            } else {
                for (int i = 0; i < m; ++i) {
                    svld1_hor_za32(0, i, cols, c + (size_t)i * ldc + j);
                }
            }
            for (int p = 0; p < count; ++p) {
                const svfloat32_t lhs = svld1_f32(rows, pack[p]);
                const svfloat32_t rhs = svld1_f32(cols, b + (size_t)(kb + p) * ldb + j);
                svmopa_za32_f32_m(0, rows, cols, lhs, rhs);
            }
            for (int i = 0; i < m; ++i) {
                svst1_hor_za32(0, i, cols, c + (size_t)i * ldc + j);
            }
            j += width;
        }
        kb += count;
    }
}
/* Reorient up to sixteen A rows inside ZA and pad its unused rows with zeros.
   Each four consecutive packed K vectors can then be loaded in one instruction. */
__attribute__((always_inline)) static inline void
cob_sme_pack_short_a(int m, int count, const float* a, int lda,
                     float* dst) __arm_streaming __arm_inout("za")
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

__attribute__((always_inline)) static inline void
cob_sme_short_k_tile(int count, const float* packed, const float* b, int stride,
                     svcount_t columns) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t all4 = svptrue_c32();
    int p = 0;
    for (; count - p >= 4; p += 4) {
        svfloat32x4_t a4 = svld1_f32_x4(all4, packed + (size_t)p * 16);
#define COB_SME_SHORT_K_STEP(kk)                                                                     \
    do {                                                                                             \
        svfloat32x4_t bv = svld1_f32_x4(columns, b + (size_t)(p + kk) * stride);                     \
        svfloat32_t av = svget4_f32(a4, kk);                                                         \
        svmopa_za32_f32_m(0, all, all, av, svget4_f32(bv, 0));                                       \
        svmopa_za32_f32_m(1, all, all, av, svget4_f32(bv, 1));                                       \
        svmopa_za32_f32_m(2, all, all, av, svget4_f32(bv, 2));                                       \
        svmopa_za32_f32_m(3, all, all, av, svget4_f32(bv, 3));                                       \
    } while (0)
        COB_SME_SHORT_K_STEP(0);
        COB_SME_SHORT_K_STEP(1);
        COB_SME_SHORT_K_STEP(2);
        COB_SME_SHORT_K_STEP(3);
#undef COB_SME_SHORT_K_STEP
    }
    for (; p < count; ++p) {
        svfloat32_t av = svld1_f32(all, packed + (size_t)p * 16);
        svfloat32x4_t bv = svld1_f32_x4(columns, b + (size_t)p * stride);
        svmopa_za32_f32_m(0, all, all, av, svget4_f32(bv, 0));
        svmopa_za32_f32_m(1, all, all, av, svget4_f32(bv, 1));
        svmopa_za32_f32_m(2, all, all, av, svget4_f32(bv, 2));
        svmopa_za32_f32_m(3, all, all, av, svget4_f32(bv, 3));
    }
}

__attribute__((always_inline)) static inline void
cob_sme_write_short_c(int m, int n, float* c, int ldc, int first) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    for (int i = 0; i < m; ++i) {
        float* row = c + (size_t)i * ldc;
#define COB_SME_SHORT_TRANSFER(tile)                                                                 \
    do {                                                                                             \
        if (n > 16 * tile) {                                                                         \
            svbool_t pred = n >= 16 * (tile + 1) ? all : svwhilelt_b32_s32(16 * tile, n);            \
            if (first) {                                                                             \
                svst1_hor_za32(tile, i, pred, row + 16 * tile);                                      \
            } else {                                                                                 \
                float *out = row + 16 * tile;                                                        \
                svfloat32_t x = svread_hor_za32_f32_m(svdup_f32(0), pred, tile, i);                  \
                svst1_f32(pred, out, svadd_f32_x(pred, x, svld1_f32(pred, out)));                    \
            }                                                                                        \
        }                                                                                            \
    } while (0)
        COB_SME_SHORT_TRANSFER(0);
        COB_SME_SHORT_TRANSFER(1);
        COB_SME_SHORT_TRANSFER(2);
        COB_SME_SHORT_TRANSFER(3);
#undef COB_SME_SHORT_TRANSFER
    }
}

/* Pack only the short operand. Accumulate depth panels separately
   before adding them to C, so very long products avoid a single chain. */
__attribute__((always_inline))
static inline void cob_sme_transposed_short_rows(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc) __arm_streaming __arm_inout("za")
{
    // Bound the transpose to 32 KiB, including when a small-stack thread calls us.
    enum { panel_depth = 512 };
    _Alignas(64) float packed_a[panel_depth * 16];
    for (size_t p = 0; p < (size_t)k; p += panel_depth) {
        const int depth = (int)min_size(panel_depth, k - p);
        cob_sme_pack_short_a(m, depth, a + p, lda, packed_a);
        for (size_t j = 0; j < (size_t)n; j += 64) {
            const int width = (int)min_size(64, n - j);
            const svcount_t mask = svwhilelt_c32_u64(0, width, 4);
            svzero_za();
            cob_sme_short_k_tile(depth, packed_a, b + p * ldb + j, ldb, mask);
            cob_sme_write_short_c(m, width, c + j, ldc, p == 0);
        }
    }
}

__arm_new("za") __arm_locally_streaming
int cob_sgemm_sme_few_rows(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (svcntsw() != 16 || m < 1 || m > 16) {
        return 0;
    }
    if (m == 1) {
        cob_sme_vector_rows(1, n, k, a, lda, b, ldb, c, ldc);
    } else if (m == 2) {
        cob_sme_vector_rows(2, n, k, a, lda, b, ldb, c, ldc);
    } else if (m == 3) {
        cob_sme_vector_rows(3, n, k, a, lda, b, ldb, c, ldc);
    } else if (m == 4) {
        cob_sme_vector_rows(4, n, k, a, lda, b, ldb, c, ldc);
    } else if (m >= 8 || n < 4096) {
        cob_sme_transposed_short_rows(m, n, k, a, lda, b, ldb, c, ldc);
    } else {
        cob_sme_outer_rows(m, n, k, a, lda, b, ldb, c, ldc);
    }
    return 1;
}

__attribute__((always_inline)) static inline svfloat32_t
cob_sme_add4(svfloat32x4_t group) __arm_streaming
{
    const svbool_t all = svptrue_b32();
    svfloat32_t lo = svadd_f32_x(all, svget4_f32(group, 0), svget4_f32(group, 1));
    svfloat32_t hi = svadd_f32_x(all, svget4_f32(group, 2), svget4_f32(group, 3));
    return svadd_f32_x(all, lo, hi);
}

/* Multiply a row-major A by one column of B. Each row owns a group of 64
   partial sums in ZA. All lanes contribute to the final dot product. */
__attribute__((always_inline)) static inline void
cob_sme_dot_tile(int rows, int k, const float *a, int lda, const float *b, float *c, int ldc,
                 int first) __arm_streaming __arm_inout("za")
{
    const svcount_t full = svptrue_c32();
    svzero_za();
    int p = 0;
    for (; k - p >= 64; p += 64) {
        const svfloat32x4_t bv = svld1_f32_x4(full, b + p);
        for (int i = 0; i < rows; ++i) {
            const svfloat32x4_t av = svld1_f32_x4(full, a + (size_t)i * lda + p);
            svmla_za32_f32_vg1x4(i, av, bv);
        }
    }
    if (p < k) {
        const svcount_t tail = svwhilelt_c32_u64(p, k, 4);
        const svfloat32x4_t bv = svld1_f32_x4(tail, b + p);
        for (int i = 0; i < rows; ++i) {
            const svfloat32x4_t av = svld1_f32_x4(tail, a + (size_t)i * lda + p);
            svmla_za32_f32_vg1x4(i, av, bv);
        }
    }

    if (rows >= 5 && ldc == 1) {
        /* ZA tile t contains rows t,t+4,t+8,t+12 in each 16-lane
           group. Read four consecutive columns at a time and fold
           them into four row vectors, reusing that same tile. */
#define COB_FOLD_COLUMNS(t)                                                                        \
    do {                                                                                           \
        svfloat32x4_t a = svread_ver_za32_f32_vg4(t, 0);                                           \
        svfloat32x4_t b = svread_ver_za32_f32_vg4(t, 4);                                           \
        svfloat32x4_t c = svread_ver_za32_f32_vg4(t, 8);                                           \
        svfloat32x4_t d = svread_ver_za32_f32_vg4(t, 12);                                          \
        svwrite_za32_f32_vg1x4(t, a);                                                              \
        svadd_za32_f32_vg1x4(t, b);                                                                \
        svadd_za32_f32_vg1x4(t, c);                                                                \
        svadd_za32_f32_vg1x4(t, d);                                                                \
    } while (0)
        COB_FOLD_COLUMNS(0);
        COB_FOLD_COLUMNS(1);
        COB_FOLD_COLUMNS(2);
        COB_FOLD_COLUMNS(3);
#undef COB_FOLD_COLUMNS
        const svbool_t mask = svwhilelt_b32_s32(0, rows);
        const svfloat32_t v0 = cob_sme_add4(svread_za32_f32_vg1x4(0));
        const svfloat32_t v1 = cob_sme_add4(svread_za32_f32_vg1x4(1));
        const svfloat32_t v2 = cob_sme_add4(svread_za32_f32_vg1x4(2));
        const svfloat32_t v3 = cob_sme_add4(svread_za32_f32_vg1x4(3));
        /* Interleave the four tiles to restore row order. */
        svfloat32_t out = cob_sme_add4(svzip_f32_x4(svcreate4_f32(v0, v1, v2, v3)));
        if (!first) out = svadd_f32_x(mask, out, svld1_f32(mask, c));
        svst1_f32(mask, c, out);
        return;
    }
    const svbool_t lanes = svptrue_b32();
    for (int i = 0; i < rows; ++i) {
        const svfloat32x4_t result = svread_za32_f32_vg1x4(i);
        const svfloat32_t s01 = svadd_f32_x(lanes, svget4_f32(result, 0), svget4_f32(result, 1));
        const svfloat32_t s23 = svadd_f32_x(lanes, svget4_f32(result, 2), svget4_f32(result, 3));
        const float sum = svaddv_f32(lanes, svadd_f32_x(lanes, s01, s23));
        float *output = c + (size_t)i * ldc;
        *output = first ? sum : *output + sum;
    }
}

__arm_new("za") __arm_locally_streaming
int cob_sgemm_sme_one_column(int m, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (svcntsw() != 16) {
        return 0;
    }
    enum { panel = 2048, row_tile = 16 };
    _Alignas(64) float packed[panel];
    for (int p = 0; p < k;) {
        int count = k - p;
        const float* vector = b + (size_t)p * ldb;
        if (ldb != 1) {
            count = count < panel ? count : panel;
            for (int q = 0; q < count; ++q) {
                packed[q] = vector[(size_t)q * ldb];
            }
            vector = packed;
        }
        int i = 0;
        for (; m - i >= row_tile; i += row_tile) {
            cob_sme_dot_tile(row_tile, count, a + (size_t)i * lda + p, lda,
                vector, c + (size_t)i * ldc, ldc, p == 0);
        }
        if (i < m) {
            cob_sme_dot_tile(m - i, count, a + (size_t)i * lda + p, lda,
                vector, c + (size_t)i * ldc, ldc, p == 0);
        }
        p += count;
    }
    return 1;
}

/* Each half-product uses 16-row tiles and 64-element K steps. Each operand is
   either one quadrant or the elementwise sum/difference of two quadrants.
   Combine while loading the native leaf's packed representation. */
#include <stddef.h>

__attribute__((always_inline))
static inline svfloat32x4_t load_four(const float* src, ptrdiff_t delta, int sign, svcount_t p4)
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

__attribute__((always_inline))
static inline void fused_pack_a(const float* src, ptrdiff_t delta, int sign,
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

__attribute__((always_inline))
static inline void fused_pack_b(const float* src, ptrdiff_t delta, int sign, size_t ld,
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

typedef struct {
    size_t m, n, k, kc, nc, lda, ldb, ldc;
    float* packed_a;
    float* packed_b;
    float* product;
} FusedWorkspace;

#ifndef COB_FUSED_MC
#define COB_FUSED_MC 128
#endif

/* Reuse the packed sum of A across all column blocks. The last two
   products add directly to the accumulated output quadrants. */
__attribute__((noinline))
static void fused_product(FusedWorkspace* w, const float* a, const float* a2, int add_a,
    const float* b, const float* b2, int add_b, float* c, size_t ldc, bool accumulate)
    __arm_streaming __arm_inout("za")
{
    const size_t m = w->m, n = w->n, k = w->k, kc = w->kc, nc = w->nc;
    const ptrdiff_t da = a2 ? a2 - a : 0, db = b2 ? b2 - b : 0;
    PfCursor cursor = {0};
    _Alignas(64) float scratch[16*64];
    for (size_t kk = 0; kk < k; kk += kc) {
        size_t klen = min_size(kc, k - kk);
        if (add_a == 0) fused_pack_a(a, 0, 0, w->lda, m, kk, klen, kc, w->packed_a);
        else if (add_a > 0) fused_pack_a(a, da, 1, w->lda, m, kk, klen, kc, w->packed_a);
        else fused_pack_a(a, da, -1, w->lda, m, kk, klen, kc, w->packed_a);
        for (size_t jj = 0; jj < n; jj += nc) {
            size_t nn = min_size(nc, n - jj);
            if (add_b == 0) fused_pack_b(b, 0, 0, w->ldb, jj, nn, kk, klen, kc, w->packed_b);
            else if (add_b > 0) fused_pack_b(b, db, 1, w->ldb, jj, nn, kk, klen, kc, w->packed_b);
            else fused_pack_b(b, db, -1, w->ldb, jj, nn, kk, klen, kc, w->packed_b);
            for (size_t i = 0; i < m; i += COB_FUSED_MC) {
                const size_t mm = min_size(COB_FUSED_MC, m - i);
                compute_block(c, ldc, i, mm, jj, nn, klen,
                    kk == 0 && !accumulate, kc, kc, w->packed_a + i * kc,
                    w->packed_b, scratch, &cursor);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static int fused_tiles(FusedWorkspace* w, const float* a, const float* b, float* c)
{
    if (svcntsw() != 16) return 0;
    const size_t m = w->m, n = w->n, k = w->k, ldc = w->ldc;
    const float *a11 = a, *a12 = a + k, *a21 = a + m*w->lda, *a22 = a21 + k;
    const float *b11 = b, *b12 = b + n, *b21 = b + k*w->ldb, *b22 = b21 + n;
    float *c11 = c, *c12 = c + n, *c21 = c + m*ldc, *c22 = c21 + n;
    /* Form M1 - M2 directly. A large M4 can destroy this difference
       if it is added to both terms before the subtraction. */
    fused_product(w, a21, a22, 1, b11, NULL, 0, c21, ldc, false);
    fused_product(w, a11, NULL, 0, b12, b22, -1, c12, ldc, false);
    fused_product(w, a22, NULL, 0, b21, b11, -1, c11, ldc, false);
    fused_product(w, a11, a22, 1, b11, b22, 1, c22, ldc, false);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; j += 16) {
            const svbool_t pg = svwhilelt_b32_u64(j, n);
            size_t pos = i*ldc + j;
            svfloat32_t m1 = svld1_f32(pg, c22+pos), m2 = svld1_f32(pg, c21+pos);
            svfloat32_t m4 = svld1_f32(pg, c11+pos), m3 = svld1_f32(pg, c12+pos);
            svst1_f32(pg, c11+pos, svadd_f32_x(pg, m1, m4));
            svst1_f32(pg, c21+pos, svadd_f32_x(pg, m2, m4));
            svst1_f32(pg, c22+pos, svadd_f32_x(pg, svsub_f32_x(pg, m1, m2), m3));
        }
    }
    /* Complete M5 before adding it to C12 and subtracting it from C11.
       A single column block of temporary output is enough, independent
       of the number of depth panels. */
    FusedWorkspace slab = *w;
    for (size_t col = 0; col < n; col += w->nc) {
        slab.n = min_size(w->nc, n - col);
        float* tmp = w->product;
        fused_product(&slab, a11, a12, 1, b22 + col, NULL, 0, tmp, w->nc, false);
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < slab.n; j += 16) {
                const svbool_t pg = svwhilelt_b32_u64(j, slab.n);
                size_t pos = i*ldc + col + j;
                svfloat32_t p = svld1_f32(pg, tmp + i*w->nc + j);
                svst1_f32(pg, c11+pos, svsub_f32_x(pg, svld1_f32(pg, c11+pos), p));
                svst1_f32(pg, c12+pos, svadd_f32_x(pg, svld1_f32(pg, c12+pos), p));
            }
        }
    }
    fused_product(w, a21, a11, -1, b11, b12, 1, c22, ldc, true);
    fused_product(w, a12, a22, -1, b21, b22, 1, c11, ldc, true);
    return 1;
}

#ifndef COB_FUSED_KC
#define COB_FUSED_KC 1024
#endif
#ifndef COB_FUSED_NC
#define COB_FUSED_NC 1024
#endif
#if COB_FUSED_MC < 16 || COB_FUSED_MC % 16 || COB_FUSED_NC < 64 || COB_FUSED_NC % 64 || \
    COB_FUSED_KC < 64 || COB_FUSED_KC % 64
#error "Fused blocks require 16-row, 64-column and 64-depth alignment"
#endif

int cob_sgemm_sme_fused_tiles(int rows, int cols, int depth, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (rows < 32 || cols < 32 || depth < 128 || rows > 16384 || cols > 16384 ||
        depth > 32768 || rows%2 || cols%2 || depth%2) return 0;
    const size_t m = rows/2, n = cols/2, k = depth/2;
    /* Balance the last two blocks instead of ending on a narrow panel. */
    const size_t kparts = (k+COB_FUSED_KC-1)/COB_FUSED_KC;
    const size_t kc = (k+64*kparts-1)/(64*kparts)*64;
    const size_t nparts = (n+COB_FUSED_NC-1)/COB_FUSED_NC;
    const size_t nc = (n+64*nparts-1)/(64*nparts)*64;
    const size_t packed_a = (m+15)/16*16*kc, packed_b = nc*kc;
    float* workspace = aligned_alloc(64, (packed_a + packed_b + m * nc) * sizeof(float));
    if (!workspace) return 0;
    FusedWorkspace w = {m, n, k, kc, nc, (size_t)lda, (size_t)ldb, (size_t)ldc,
                        workspace, workspace + packed_a, workspace + packed_a + packed_b};
    int ok = fused_tiles(&w, a, b, c);
    free(workspace);
    return ok;
}

int cob_sgemm_strassen_fused_square(int n, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (n < 128 || n % 128 != 0) return 0;
    return cob_sgemm_sme_fused_tiles(n, n, n, a, lda, b, ldb, c, ldc);
}
/* A packed 16-row panel feeds four 16-column SME tiles for small SGEMM. */
__attribute__((always_inline))
static inline void cob_sme_tiny_step(int groups,int p,svbool_t rows,svbool_t c0,svbool_t c1,
                              svbool_t c2,svbool_t c3,const float *pack,const float *b,int ldb)
    __arm_streaming __arm_inout("za")
{
    svfloat32_t a=svld1_f32(rows,pack+16*p);
    const float *r=b+(size_t)p*ldb;
    svmopa_za32_f32_m(0,rows,c0,a,svld1_f32(c0,r));
    if (groups>1) svmopa_za32_f32_m(1,rows,c1,a,svld1_f32(c1,r+16));
    if (groups>2) svmopa_za32_f32_m(2,rows,c2,a,svld1_f32(c2,r+32));
    if (groups>3) svmopa_za32_f32_m(3,rows,c3,a,svld1_f32(c3,r+48));
}

__attribute__((always_inline))
static inline void cob_sme_tiny_tile(int groups,int rows,int width,int k,const float *pack,const float *b,
                        int ldb,float *c,int ldc) __arm_streaming __arm_inout("za")
{
    svbool_t r=svwhilelt_b32_s32(0,rows), c0=svwhilelt_b32_s32(0,width);
    svbool_t c1=svwhilelt_b32_s32(16,width), c2=svwhilelt_b32_s32(32,width), c3=svwhilelt_b32_s32(48,width);
    svzero_za();
    int p=0;
    for (;p+8<=k;p+=8) {
#pragma clang loop unroll(full)
        for (int t=0;t<8;++t) cob_sme_tiny_step(groups,p+t,r,c0,c1,c2,c3,pack,b,ldb);
    }
    for (;p<k;++p) cob_sme_tiny_step(groups,p,r,c0,c1,c2,c3,pack,b,ldb);
    for (int i=0;i<rows;++i) {
        float *out=c+(size_t)i*ldc;
        svst1_hor_za32(0,i,c0,out);
        if (groups>1) svst1_hor_za32(1,i,c1,out+16);
        if (groups>2) svst1_hor_za32(2,i,c2,out+32);
        if (groups>3) svst1_hor_za32(3,i,c3,out+48);
    }
}

/* 32x32 four-accumulator outer product with row-major B. Consecutive A
   vectors provide 16 or 32 rows in each step. Sizes are always multiples
   of the 16-lane streaming vector length. */
__attribute__((always_inline))
static inline void cob_sme_regular_pack(int mr, int k, const float* a, int lda, float* ap)
    __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    for (int p = 0; p < k; p += 16) {
        for (uint32_t r = 0; r < 16; ++r) {
            const float *top = a + (size_t)r * lda + p;
            svld1_hor_za32(0, r, pg, top);
            if (mr == 32) svld1_hor_za32(1, r, pg, top + 16*(size_t)lda);
        }
        for (uint32_t t = 0; t < 16; ++t) {
            float* dest = ap + (p + t)*mr;
            svst1_ver_za32(0, t, pg, dest);
            if (mr == 32) svst1_ver_za32(1, t, pg, dest + 16);
        }
    }
}

__attribute__((always_inline))
static inline void cob_sme_regular_tile(int mr, int nr, int k, const float* ap, const float* b,
    int ldb, float* c, int ldc) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t group = svptrue_c32();
    svzero_za();
    for (int p = 0; p < k; p += 4) {
        svfloat32x4_t a01 = svld1_f32_x4(group, ap + p*mr);
        svfloat32x4_t a23 = a01;
        if (mr == 32) a23 = svld1_f32_x4(group, ap + p*mr + 64);
#define STEP(off, va, idx, other) do { \
            const float* row = b + (size_t)(p + off)*ldb; \
            svfloat32_t rhs0, rhs1; \
            if (nr == 32) { \
                svfloat32x2_t rhs = svld1_f32_x2(group,row); \
                rhs0 = svget2_f32(rhs,0); rhs1 = svget2_f32(rhs,1); \
            } else { rhs0 = svld1_f32(pg,row); rhs1 = rhs0; } \
            svmopa_za32_f32_m(0, pg, pg, svget4_f32(va,idx), rhs0); \
            if (nr == 32) svmopa_za32_f32_m(1,pg,pg,svget4_f32(va,idx),rhs1); \
            if (mr == 32) { \
                svmopa_za32_f32_m(2,pg,pg,svget4_f32(va,other),rhs0); \
                if (nr == 32) svmopa_za32_f32_m(3,pg,pg,svget4_f32(va,other),rhs1); \
            } \
        } while (0)
        if (mr == 32) {
            STEP(0,a01,0,1); STEP(1,a01,2,3);
            STEP(2,a23,0,1); STEP(3,a23,2,3);
        } else {
            STEP(0,a01,0,0); STEP(1,a01,1,1);
            STEP(2,a01,2,2); STEP(3,a01,3,3);
        }
#undef STEP
    }
    for (uint32_t i = 0; i < 16; ++i) {
        float *row = c + (size_t)i*ldc;
        svst1_hor_za32(0, i, pg, row);
        if (nr == 32) svst1_hor_za32(1,i,pg,row+16);
        if (mr == 32) {
            svst1_hor_za32(2,i,pg,row+16*(size_t)ldc);
            if (nr == 32) svst1_hor_za32(3,i,pg,row+16*(size_t)ldc+16);
        }
    }
}

__attribute__((always_inline))
static inline void cob_sme_regular_band(int mr, int n, int k, const float* a, int lda, const float* b, int ldb,
    float* c, int ldc, float* ap) __arm_streaming __arm_inout("za")
{
    cob_sme_regular_pack(mr,k,a,lda,ap);
    int j=0;
    for (; j+32<=n; j+=32) cob_sme_regular_tile(mr,32,k,ap,b+j,ldb,c+j,ldc);
    if (j<n) cob_sme_regular_tile(mr,16,k,ap,b+j,ldb,c+j,ldc);
}


__attribute__((always_inline))
static inline void cob_sme_regular_grid(int m,int n,int k,const float* a,int lda,const float* b,int ldb,
                           float* c,int ldc) __arm_streaming __arm_inout("za")
{
    _Alignas(64) float ap[32*96];
    int i=0;
    for (; i+32<=m; i+=32) cob_sme_regular_band(32,n,k,a+(size_t)i*lda,lda,b,ldb,c+(size_t)i*ldc,ldc,ap);
    if (i<m) cob_sme_regular_band(16,n,k,a+(size_t)i*lda,lda,b,ldb,c+(size_t)i*ldc,ldc,ap);
}

__arm_new("za") __arm_locally_streaming
__attribute__((noinline)) static int cob_sme_tiny_legacy(int m,int n,int k,const float *a,int lda,const float *b,int ldb,float *c,int ldc)
{
    if (svcntsw()!=16 || k>96) return 0;
    if (((m | n | k) & 15) == 0 && m >= 32 && k >= 32 &&
        ((m + 31) / 32) * ((n + 31) / 32) <= (m / 16) * ((n + 63) / 64)) {
        if (m == n && n == k) {
            switch (m) {
            case 16: cob_sme_regular_grid(16,16,16,a,lda,b,ldb,c,ldc); break;
            case 32: cob_sme_regular_grid(32,32,32,a,lda,b,ldb,c,ldc); break;
            case 48: cob_sme_regular_grid(48,48,48,a,lda,b,ldb,c,ldc); break;
            case 64: cob_sme_regular_grid(64,64,64,a,lda,b,ldb,c,ldc); break;
            case 80: cob_sme_regular_grid(80,80,80,a,lda,b,ldb,c,ldc); break;
            case 96: cob_sme_regular_grid(96,96,96,a,lda,b,ldb,c,ldc); break;
            }
        } else {
            cob_sme_regular_grid(m,n,k,a,lda,b,ldb,c,ldc);
        }
        return 1;
    }
    _Alignas(64) float pack[96*16];
    for (int base=0;base<m;base+=16) {
        int rows=m-base<16?m-base:16;
        svbool_t rowmask=svwhilelt_b32_s32(0,rows);
        for (int kb=0;kb<k;kb+=16) {
            int count=k-kb<16?k-kb:16;
            svbool_t kmask=svwhilelt_b32_s32(0,count);
            for (int i=0;i<rows;++i) svld1_hor_za32(0,i,kmask,a+(size_t)(base+i)*lda+kb);
            for (int p=0;p<count;++p) svst1_ver_za32(0,p,rowmask,pack+(kb+p)*16);
        }
        for (int col=0;col<n;col+=64) {
            int width=n-col<64?n-col:64;
            float *out=c+(size_t)base*ldc+col;
            if (width>48) cob_sme_tiny_tile(4,rows,width,k,pack,b+col,ldb,out,ldc);
            else if (width>32) cob_sme_tiny_tile(3,rows,width,k,pack,b+col,ldb,out,ldc);
            else if (width>16) cob_sme_tiny_tile(2,rows,width,k,pack,b+col,ldb,out,ldc);
            else cob_sme_tiny_tile(1,rows,width,k,pack,b+col,ldb,out,ldc);
        }
    }
    return 1;
}

/* Move four independent source rows into ZA in one instruction. Reading four
   columns back as a vector group writes 64 packed floats with a single store. */
__attribute__((always_inline)) static inline void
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
__attribute__((always_inline)) static inline void
cob_rect_pack(int panel_rows, int k, const float *a, int lda,
              float *packed) __arm_streaming __arm_inout("za")
{
    for (int row = 0; row < panel_rows; row += 16)
        for (int p = 0; p < k; p += 16)
            cob_rect_pack16(a + (size_t)row * lda + p, lda, packed + (size_t)row * k + 16 * p);
}
__attribute__((always_inline)) static inline void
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
__attribute__((always_inline)) static inline void
cob_rect_band(int h, int n, int k, const float *a, int lda, const float *b, int ldb, float *c,
              int ldc, float *packed) __arm_streaming __arm_inout("za")
{
    cob_rect_pack(h, k, a, lda, packed);
    for (int j = 0; j < n; j += 16)
        cob_rect_tile(h, k, packed, b + j, ldb, c + j, ldc);
}
__attribute__((always_inline)) static inline void
cob_rect_grid(int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c,
              int ldc) __arm_streaming __arm_inout("za")
{
    _Alignas(64) float packed[64 * 96];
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
    if (svcntsw() != 16 || k > 96) return 0;
    cob_rect_grid(m, n, k, a, lda, b, ldb, c, ldc);
    return 1;
}

/* The first twelve depth slices of both row panels live in Z registers.
   Later slices take a compact tile-major stack path. */
__attribute__((always_inline)) static inline void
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

__attribute__((always_inline)) static inline void
cob_small_compute(int m,int n,int k,const float *a,int lda,const float *b,int ldb,float *c,int ldc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t full=svptrue_b32();
    const svcount_t group=svptrue_c32();
    const svbool_t rows=svwhilelt_b32_s32(0,m-16), cols=svwhilelt_b32_s32(0,n-16);
    _Alignas(64) float upper[36*16],lower[36*16];
    for (int p=16;p<k;p+=16) {
        int rem=k-p<16?k-p:16;
        cob_small_input(m,rem,a+p,lda);
        for (int j=0;j<rem;j+=4) {
            svst1_f32_x4(group,upper+16*(p+j-12),svread_ver_za32_f32_vg4(0,j));
            svst1_f32_x4(group,lower+16*(p+j-12),svread_ver_za32_f32_vg4(1,j));
        }
    }
    cob_small_input(m,16,a,lda);
    svst1_f32_x4(group,upper,svread_ver_za32_f32_vg4(0,12));
    svst1_f32_x4(group,lower,svread_ver_za32_f32_vg4(1,12));
    svfloat32x4_t u0=svread_ver_za32_f32_vg4(0,0), d0=svread_ver_za32_f32_vg4(1,0);
    svfloat32x4_t u4=svread_ver_za32_f32_vg4(0,4), d4=svread_ver_za32_f32_vg4(1,4);
    svfloat32x4_t u8=svread_ver_za32_f32_vg4(0,8), d8=svread_ver_za32_f32_vg4(1,8);
    svzero_za();
#define PRODUCT(P,U,D) do { \
    const float *rhs_=b+(size_t)(P)*ldb; \
    svfloat32_t lo_=svld1_f32(full,rhs_), hi_=svld1_f32(cols,rhs_+16); \
    svmopa_za32_f32_m(0,full,full,U,lo_); svmopa_za32_f32_m(1,full,cols,U,hi_); \
    svmopa_za32_f32_m(2,rows,full,D,lo_); svmopa_za32_f32_m(3,rows,cols,D,hi_); \
} while (0)
#define FOUR(P,U,D) do { \
    PRODUCT(P,svget4_f32(U,0),svget4_f32(D,0)); PRODUCT(P+1,svget4_f32(U,1),svget4_f32(D,1)); \
    PRODUCT(P+2,svget4_f32(U,2),svget4_f32(D,2)); PRODUCT(P+3,svget4_f32(U,3),svget4_f32(D,3)); \
} while (0)
    FOUR(0,u0,d0); FOUR(4,u4,d4); FOUR(8,u8,d8);
    int p=12;
    for (;p+4<=k;p+=4) {
        svfloat32x4_t u=svld1_f32_x4(group,upper+16*(p-12));
        svfloat32x4_t d=svld1_f32_x4(group,lower+16*(p-12));
        FOUR(p,u,d);
    }
    for (;p<k;++p) {
        svfloat32_t u=svld1_f32(full,upper+16*(p-12)), d=svld1_f32(full,lower+16*(p-12));
        PRODUCT(p,u,d);
    }
#undef FOUR
#undef PRODUCT
    for (int r=0;r<16;++r) {
        svst1_hor_za32(0,r,full,c+(size_t)r*ldc);
        svst1_hor_za32(1,r,cols,c+(size_t)r*ldc+16);
    }
    for (int r=0;r<m-16;++r) {
        svst1_hor_za32(2,r,full,c+(size_t)(r+16)*ldc);
        svst1_hor_za32(3,r,cols,c+(size_t)(r+16)*ldc+16);
    }
}

__arm_new("za") __arm_locally_streaming static int
cob_small_entry(int m,int n,int k,const float *a,int lda,const float *b,int ldb,float *c,int ldc)
{
    if (svcntsw()!=16) return 0;
    if (m==32 && n==32 && k==32)
        cob_small_compute(32,32,32,a,lda,b,ldb,c,ldc);
    else
        cob_small_compute(m,n,k,a,lda,b,ldb,c,ldc);
    return 1;
}

/* Keep three horizontal output tiles in ZA0..2. ZA3 transposes one
   16x16 input panel, and four adjacent A columns leave ZA together. */
__attribute__((always_inline)) static inline void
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

__attribute__((always_inline)) static inline void
cob_edge_dot(int bands, int full_pair, svbool_t last, svfloat32_t left, const float *right)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all=svptrue_b32();
    svfloat32_t r0,r1;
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

__attribute__((always_inline)) static inline void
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
    for(int i=0;i<rows;++i) {
        float *r=c+(size_t)i*ldc;
        svst1_hor_za32(0,i,all,r);
        svst1_hor_za32(1,i,full_pair?all:last,r+16);
        if (bands==3) svst1_hor_za32(2,i,last,r+32);
    }
}

__attribute__((always_inline)) static inline void
cob_edge_shape(int bands,int m,int n,int k,const float *a,int lda,
               const float *b,int ldb,float *c,int ldc)
    __arm_streaming __arm_inout("za")
{
    for (int i=0;i<32;i+=16)
        cob_edge_panel(bands,16,n,k,a+(size_t)i*lda,lda,b,ldb,c+(size_t)i*ldc,ldc);
    cob_edge_panel(bands,m-32,n,k,a+32*(size_t)lda,lda,b,ldb,c+32*(size_t)ldc,ldc);
}

__arm_new("za") __arm_locally_streaming static int
cob_edge_entry(int m,int n,int k,const float *a,int lda,const float *b,int ldb,float *c,int ldc)
{
    if (svcntsw()!=16) return 0;
    if (n<=32) cob_edge_shape(2,m,n,k,a,lda,b,ldb,c,ldc);
    else cob_edge_shape(3,m,n,k,a,lda,b,ldb,c,ldc);
    return 1;
}

int cob_sgemm_sme_tiny(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                       float *c, int ldc)
{
    /* The public entry checked pointers, strides, non-aliasing and 16..96 bounds. */
    if (m>=33 && m<=48 && n>=17 && n<=48 && k>=16 && k<=48)
        return cob_edge_entry(m,n,k,a,lda,b,ldb,c,ldc);
    if (m>16 && m<=32 && n>16 && n<=32 && k>=16 && k<=48)
        return cob_small_entry(m,n,k,a,lda,b,ldb,c,ldc);
    if (((m | n | k) & 15) == 0 && m > 16 && n == 16 && k >= 32)
        return cob_rect_entry(m, n, k, a, lda, b, ldb, c, ldc);
    return cob_sme_tiny_legacy(m, n, k, a, lda, b, ldb, c, ldc);
}

/* Stream one 64-column B panel through the first row tile. Keeping its packed
   copy in the cache lets every subsequent A panel use the existing SME kernel. */
__attribute__((always_inline)) static inline void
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
#include "../../src/cob_sme_wide.inc"

int cob_sgemm_sme_classical(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, int max_depth)
{
    /* On a wide, shallow product, packing a wider stripe once avoids
       both strided cache conflicts and repeated transposes of A. */
    if (m >= 64 && k >= 16 && k <= 192 &&
        (n >= 3072 || (m >= 256 && n >= 1536 && (size_t)n*k >= 128*1024)))
        return cob_sme_resident_b(m, n, k, a, lda, b, ldb, c, ldc);
    if (m >= 17 && n < 64)
        return cob_sme_narrow(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    /* Avoid repeated strided reads of B once the panel outgrows L2
       or its row stride maps the same columns to too few cache sets. */
    if (m >= 17 && (n < 256 ||
        (n <= 512 && ldb % 512 != 0 && (m < 256 || n % 64 != 0)) ||
        (n <= 2304 && (k <= 192 || (ldb % 512 != 0 && k <= 1152))) ||
        (k <= 64 && (size_t)n*k <= 256*1024)))
        return cob_sme_direct_rows(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    /* A is consumed many times on wide products. Pack it once when
       the full depth fits in one slice and bounds the workspace. */
    if (m >= 256 && m <= 4096 && n >= 1024 && k >= 128 && k <= max_depth &&
        (n >= 3*m || (n >= m && (n >= 3072 || (size_t)n*k >= 3*1024*1024))))
        return cob_sme_stream_columns(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    if (m >= 32 && n >= 128 && k >= 128 && k <= max_depth &&
        (m >= 256 || n <= 3*m) && (n <= 2048 || (m >= 1024 && k >= 1024)))
        return cob_sme_resident_b(m, n, k, a, lda, b, ldb, c, ldc);
    if (m >= 17 && m <= 512 && n >= 256 && k >= 64 &&
        (m < 256 || n >= 2*m))
        return cob_sme_stream_columns(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    if (m >= 256 && n >= 128 && k >= 128)
        return cob_sme_stream_rows(m, n, k, a, lda, b, ldb, c, ldc, (size_t)max_depth);
    return cob_sgemm_sme_packed(256, m, n, k, a, lda, b, ldb, c, ldc);
}
