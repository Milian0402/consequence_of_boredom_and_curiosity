/* Portable and SIMD paths for packed B, packed A and B, and partial NEON tiles. */

#if defined(COB_USE_NEON)
static void cob_sgemm_8x8_neon_packed_b(
    int k,
    const float* a,
    int lda,
    const float* packed_b,
    float* c,
    int ldc)
{
    float32x4_t c00 = vdupq_n_f32(0.0f);
    float32x4_t c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f);
    float32x4_t c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f);
    float32x4_t c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f);
    float32x4_t c31 = vdupq_n_f32(0.0f);
    float32x4_t c40 = vdupq_n_f32(0.0f);
    float32x4_t c41 = vdupq_n_f32(0.0f);
    float32x4_t c50 = vdupq_n_f32(0.0f);
    float32x4_t c51 = vdupq_n_f32(0.0f);
    float32x4_t c60 = vdupq_n_f32(0.0f);
    float32x4_t c61 = vdupq_n_f32(0.0f);
    float32x4_t c70 = vdupq_n_f32(0.0f);
    float32x4_t c71 = vdupq_n_f32(0.0f);

    for (int p = 0; p < k; ++p) {
        const float* bp = packed_b + (size_t)p * (size_t)COB_SGEMM_NR;
        const float32x4_t b0 = vld1q_f32(bp);
        const float32x4_t b1 = vld1q_f32(bp + 4);

        const float a0 = a[0 * lda + p];
        const float a1 = a[1 * lda + p];
        const float a2 = a[2 * lda + p];
        const float a3 = a[3 * lda + p];
        const float a4 = a[4 * lda + p];
        const float a5 = a[5 * lda + p];
        const float a6 = a[6 * lda + p];
        const float a7 = a[7 * lda + p];

        c00 = vfmaq_n_f32(c00, b0, a0);
        c01 = vfmaq_n_f32(c01, b1, a0);
        c10 = vfmaq_n_f32(c10, b0, a1);
        c11 = vfmaq_n_f32(c11, b1, a1);
        c20 = vfmaq_n_f32(c20, b0, a2);
        c21 = vfmaq_n_f32(c21, b1, a2);
        c30 = vfmaq_n_f32(c30, b0, a3);
        c31 = vfmaq_n_f32(c31, b1, a3);
        c40 = vfmaq_n_f32(c40, b0, a4);
        c41 = vfmaq_n_f32(c41, b1, a4);
        c50 = vfmaq_n_f32(c50, b0, a5);
        c51 = vfmaq_n_f32(c51, b1, a5);
        c60 = vfmaq_n_f32(c60, b0, a6);
        c61 = vfmaq_n_f32(c61, b1, a6);
        c70 = vfmaq_n_f32(c70, b0, a7);
        c71 = vfmaq_n_f32(c71, b1, a7);
    }

    vst1q_f32(c + 0 * ldc, c00);
    vst1q_f32(c + 0 * ldc + 4, c01);
    vst1q_f32(c + 1 * ldc, c10);
    vst1q_f32(c + 1 * ldc + 4, c11);
    vst1q_f32(c + 2 * ldc, c20);
    vst1q_f32(c + 2 * ldc + 4, c21);
    vst1q_f32(c + 3 * ldc, c30);
    vst1q_f32(c + 3 * ldc + 4, c31);
    vst1q_f32(c + 4 * ldc, c40);
    vst1q_f32(c + 4 * ldc + 4, c41);
    vst1q_f32(c + 5 * ldc, c50);
    vst1q_f32(c + 5 * ldc + 4, c51);
    vst1q_f32(c + 6 * ldc, c60);
    vst1q_f32(c + 6 * ldc + 4, c61);
    vst1q_f32(c + 7 * ldc, c70);
    vst1q_f32(c + 7 * ldc + 4, c71);
}
#endif

#if !defined(COB_USE_NEON) && !defined(COB_USE_APPLE_AMX)
/* Each column is an independent FP32 dot product. Keeping the eight
   columns visible together lets the compiler use its native SIMD width. */
static void cob_sgemm_4x8_packed_b(int k, const float* a, int lda,
    const float* packed_b, float* c, int ldc)
{
    float c0[8] = {0}, c1[8] = {0}, c2[8] = {0}, c3[8] = {0};
    const float* a1 = a + lda;
    const float* a2 = a1 + lda;
    const float* a3 = a2 + lda;
    for (int p = 0; p < k; ++p) {
        const float* bp = packed_b + (size_t)p * 8;
        for (int j = 0; j < 8; ++j) {
            const float b = bp[j];
            c0[j] += a[p] * b;
            c1[j] += a1[p] * b;
            c2[j] += a2[p] * b;
            c3[j] += a3[p] * b;
        }
    }
    memcpy(c, c0, sizeof(c0));
    memcpy(c + ldc, c1, sizeof(c1));
    memcpy(c + (size_t)2 * ldc, c2, sizeof(c2));
    memcpy(c + (size_t)3 * ldc, c3, sizeof(c3));
}
#endif

static void cob_sgemm_rowmajor_packed_b_fallback(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    if (m <= 0 || n <= 0 || k <= 0 || a == NULL || packed_b == NULL || c == NULL ||
        packed_b->data == NULL || packed_b->k != k || packed_b->n < n ||
        packed_b->nr <= 0 || lda < k || ldc < n) {
        return;
    }

    const int packed_nr = packed_b->nr;

    /* Keep a block of A rows in cache while traversing B's column panels. */
#if defined(COB_USE_APPLE_AMX)
    const int row_block = m;
#else
    const int row_block = 64;
#endif
    for (int row0 = 0; row0 < m;) {
        const int row_end = row0 + cob_min_i32(row_block, m - row0);
        for (int jc = 0; jc < n; jc += packed_nr) {
            const int nr = cob_min_i32(packed_nr, n - jc);
            const int panel = jc / packed_nr;
            const float* bp = packed_b->data +
                (size_t)panel * (size_t)k * (size_t)packed_nr;

            for (int ic = row0; ic < row_end; ic += COB_SGEMM_MR) {
                const int mr = cob_min_i32(COB_SGEMM_MR, row_end - ic);
                const float* at = a + (size_t)ic * (size_t)lda;
                float* ct = c + (size_t)ic * (size_t)ldc + jc;

                if (packed_nr == COB_SGEMM_NR && mr == COB_SGEMM_MR && nr == COB_SGEMM_NR) {
#if defined(COB_USE_NEON)
                    cob_sgemm_8x8_neon_packed_b(k, at, lda, bp, ct, ldc);
#elif !defined(COB_USE_APPLE_AMX)
                    cob_sgemm_4x8_packed_b(k, at, lda, bp, ct, ldc);
                    cob_sgemm_4x8_packed_b(k, at + (size_t)4 * lda, lda,
                                         bp, ct + (size_t)4 * ldc, ldc);
#else
                    cob_sgemm_tile_scalar_packed_b(mr, nr, k, at, lda, bp, packed_nr, ct, ldc);
#endif
                } else {
                    cob_sgemm_tile_scalar_packed_b(mr, nr, k, at, lda, bp, packed_nr, ct, ldc);
                }
            }
        }
        row0 = row_end;
    }
}

#if defined(COB_USE_NEON) && !defined(COB_USE_APPLE_AMX)
/* B is already zero-padded to eight columns. Reuse both NEON vectors for
   each group of up to four real input rows, then copy only valid columns. */
static void cob_sgemm_neon_bottom_tile(int rows, int cols, int k,
    const float* a, int lda, const float* packed_b, float* c, int ldc)
{
    for (int row = 0; row < rows; row += 4) {
        const int active = cob_min_i32(4, rows - row);
        const float* a0 = a + (size_t)row * lda;
        const float* a1 = active >= 2 ? a0 + lda : a0;
        const float* a2 = active >= 3 ? a1 + lda : a0;
        const float* a3 = active == 4 ? a2 + lda : a0;
        float32x4_t lo0 = vdupq_n_f32(0), hi0 = vdupq_n_f32(0);
        float32x4_t lo1 = vdupq_n_f32(0), hi1 = vdupq_n_f32(0);
        float32x4_t lo2 = vdupq_n_f32(0), hi2 = vdupq_n_f32(0);
        float32x4_t lo3 = vdupq_n_f32(0), hi3 = vdupq_n_f32(0);
        for (int p = 0; p < k; ++p) {
            const float* b = packed_b + (size_t)p * 8;
            const float32x4_t lo = vld1q_f32(b);
            const float32x4_t hi = vld1q_f32(b + 4);
            lo0 = vfmaq_n_f32(lo0, lo, a0[p]); hi0 = vfmaq_n_f32(hi0, hi, a0[p]);
            lo1 = vfmaq_n_f32(lo1, lo, a1[p]); hi1 = vfmaq_n_f32(hi1, hi, a1[p]);
            lo2 = vfmaq_n_f32(lo2, lo, a2[p]); hi2 = vfmaq_n_f32(hi2, hi, a2[p]);
            lo3 = vfmaq_n_f32(lo3, lo, a3[p]); hi3 = vfmaq_n_f32(hi3, hi, a3[p]);
        }
        float tile[4][8];
        vst1q_f32(tile[0], lo0); vst1q_f32(tile[0] + 4, hi0);
        vst1q_f32(tile[1], lo1); vst1q_f32(tile[1] + 4, hi1);
        vst1q_f32(tile[2], lo2); vst1q_f32(tile[2] + 4, hi2);
        vst1q_f32(tile[3], lo3); vst1q_f32(tile[3] + 4, hi3);
        for (int r = 0; r < active; ++r) {
            memcpy(c + (size_t)(row + r) * ldc, tile[r], (size_t)cols * sizeof(float));
        }
    }
}

static void cob_sgemm_neon_ragged(int m, int n, int k,
    const float* a, int lda, const cob_packed_b_f32* packed, float* c, int ldc)
{
    const int full_rows = m / 8 * 8;
    const int full_cols = n / 8 * 8;
    if (full_rows && full_cols) {
        cob_sgemm_rowmajor_packed_b_fallback(full_rows, full_cols, k, a, lda, packed, c, ldc);
    }
    if (full_cols < n) {
        const float* b = packed->data + (size_t)full_cols * k;
        for (int i = 0; i < full_rows; i += 8) {
            float tile[64];
            cob_sgemm_8x8_neon_packed_b(k, a + (size_t)i * lda, lda, b, tile, 8);
            for (int r = 0; r < 8; ++r) {
                memcpy(c + (size_t)(i + r) * ldc + full_cols, tile + 8 * r,
                    (size_t)(n - full_cols) * sizeof(float));
            }
        }
    }
    if (full_rows < m) {
        for (int j = 0; j < n; j += 8) {
            cob_sgemm_neon_bottom_tile(m - full_rows, cob_min_i32(8, n - j), k,
                a + (size_t)full_rows * lda, lda, packed->data + (size_t)j * k,
                c + (size_t)full_rows * ldc + j, ldc);
        }
    }
}
#endif

static void cob_sgemm_rowmajor_packed_ab_fallback(
    int m,
    int n,
    int k,
    const cob_packed_a_f32* packed_a,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    if (m <= 0 || n <= 0 || k <= 0 || packed_a == NULL || packed_b == NULL ||
        c == NULL || packed_a->data == NULL || packed_b->data == NULL ||
        packed_a->k != k || packed_b->k != k || packed_a->m < m ||
        packed_b->n < n || packed_a->mr <= 0 || packed_b->nr <= 0 || ldc < n) {
        return;
    }

    const int packed_mr = packed_a->mr;
    const int packed_nr = packed_b->nr;
    for (int ic = 0; ic < m; ic += packed_mr) {
        const int mr = cob_min_i32(packed_mr, m - ic);
        const int a_panel = ic / packed_mr;
        const float* ap = packed_a->data +
            (size_t)a_panel * (size_t)k * (size_t)packed_mr;
        for (int jc = 0; jc < n; jc += packed_nr) {
            const int nr = cob_min_i32(packed_nr, n - jc);
            const int b_panel = jc / packed_nr;
            const float* bp = packed_b->data +
                (size_t)b_panel * (size_t)k * (size_t)packed_nr;
            float* ct = c + (size_t)ic * (size_t)ldc + jc;

            for (int i = 0; i < mr; ++i) {
                for (int j = 0; j < nr; ++j) {
                    float sum = 0.0f;
                    for (int p = 0; p < k; ++p) {
                        sum += ap[(size_t)p * (size_t)packed_mr + i] *
                            bp[(size_t)p * (size_t)packed_nr + j];
                    }
                    ct[(size_t)i * (size_t)ldc + j] = sum;
                }
            }
        }
    }
}
