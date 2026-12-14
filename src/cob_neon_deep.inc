/* A short output cannot amortize packing many depth slabs. Widen
   the operands directly, accumulate in FP64, then round each result
   once. The compiler specializes the loops for each small tile. */
#if defined(__OPTIMIZE__)
#define COB_DEEP_INLINE static inline __attribute__((always_inline))
#else
#define COB_DEEP_INLINE static inline
#endif

/* Run down the depth dimension in pairs. A three-column load
   deinterleaves B without reading a fourth element past the row.
   With very few outputs, use several independent sums per dot. */
COB_DEEP_INLINE void cob_neon_dot_lanes(int rows, int n, size_t k, const float *a, size_t lda,
                                        const float *b, float *c)
{
    const int groups = n == 1 && rows <= 2 ? 4 : rows * n <= 4 ? 2 : 1;
    const int ways = rows * n <= 8 ? 2 : 1;
    float64x2_t totals[4][3][8];
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < n; ++j)
            for (int t = 0; t < groups * ways; t++) totals[i][j][t] = vdupq_n_f64(0.);
    size_t p = 0;
    for (; p + 4 * groups <= k; p += 4 * groups) {
        for (int part = 0; part < groups; part++) {
            const size_t off = p + part * 4;
            const float *y = b + off * n;
            float32x4_t v[4], w[3];
            if (n == 1)
                w[0] = vld1q_f32(y);
            else if (n == 2) {
                const float32x4x2_t cols = vld2q_f32(y);
                for (int j = 0; j < 2; j++) w[j] = cols.val[j];
            } else {
                const float32x4x3_t cols = vld3q_f32(y);
                for (int j = 0; j < 3; j++) w[j] = cols.val[j];
            }
            for (int i = 0; i < rows; i++) v[i] = vld1q_f32(a + i * lda + off);
            for (int t = 0; t < 2; t++) {
                float64x2_t right[3];
                for (int j = 0; j < n; ++j)
                    right[j] = t ? vcvt_high_f64_f32(w[j]) : vcvt_f64_f32(vget_low_f32(w[j]));
                const int slot = part * ways + t % ways;
                for (int i = 0; i < rows; ++i) {
                    const float64x2_t left =
                        t ? vcvt_high_f64_f32(v[i]) : vcvt_f64_f32(vget_low_f32(v[i]));
                    for (int j = 0; j < n; ++j)
                        totals[i][j][slot] = vfmaq_f64(totals[i][j][slot], left, right[j]);
                }
            }
        }
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < n; j++) {
            for (int span = groups * ways / 2; span; span /= 2)
                for (int t = 0; t < span; t++)
                    totals[i][j][t] = vaddq_f64(totals[i][j][t], totals[i][j][span + t]);
            double sum = vaddvq_f64(totals[i][j][0]);
            for (size_t t = p; t < k; t++) sum += (double)a[i * lda + t] * b[t * n + j];
            c[i * n + j] = (float)sum;
        }
    }
}

/* With two or four columns, each vector can instead accumulate
   two adjacent outputs. Split the chains over four depth positions
   where there is room in the register file. */
COB_DEEP_INLINE void cob_neon_dot_pairs(int rows, int n, size_t k, const float *a, size_t lda,
                                        const float *b, float *c)
{
    const int pairs = n / 2, lanes = rows * n <= 8 ? 4 : 2;
    float64x2_t totals[4][2][4];
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < pairs; ++j)
            for (int t = 0; t < lanes; t++) totals[i][j][t] = vdupq_n_f64(0.);
    size_t p = 0;
    for (; p + 4 <= k; p += 4) {
        float64x2_t input[4][2];
        for (int i = 0; i < rows; i++) {
            const float32x4_t v = vld1q_f32(a + i * lda + p);
            input[i][0] = vcvt_f64_f32(vget_low_f32(v));
            input[i][1] = vcvt_high_f64_f32(v);
        }
        for (int t = 0; t < 4; t++) {
            for (int j = 0; j < pairs; j++) {
                const float64x2_t y = vcvt_f64_f32(vld1_f32(b + (p + t) * n + 2 * j));
                for (int i = 0; i < rows; ++i) {
                    const float64x2_t x = input[i][t / 2];
                    const float64x2_t d = totals[i][j][t % lanes];
                    totals[i][j][t % lanes] =
                        t % 2 ? vfmaq_laneq_f64(d, y, x, 1) : vfmaq_laneq_f64(d, y, x, 0);
                }
            }
        }
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < pairs; j++) {
            float64x2_t sum = vaddq_f64(totals[i][j][0], totals[i][j][1]);
            if (lanes == 4) sum = vaddq_f64(sum, vaddq_f64(totals[i][j][2], totals[i][j][3]));
            for (size_t t = p; t < k; t++) {
                const float64x2_t y = vcvt_f64_f32(vld1_f32(b + t * n + 2 * j));
                sum = vfmaq_n_f64(sum, y, (double)a[i * lda + t]);
            }
            vst1_f32(c + i * n + 2 * j, vcvt_f32_f64(sum));
        }
    }
}

COB_DEEP_INLINE void cob_neon_dot_rows(int m, int n, size_t k, const float *a, size_t lda,
                                       const float *b, float *c)
{
    /* Only the two-column path uses a second block. */
    if (n == 2 && m > 4) {
        cob_neon_dot_pairs(4, 2, k, a, lda, b, c);
        a += 4 * lda;
        c += 8;
        m -= 4;
    }
    if (n == 1 || n == 3) {
        if (m == 4)
            cob_neon_dot_lanes(4, n, k, a, lda, b, c);
        else if (m == 3)
            cob_neon_dot_lanes(3, n, k, a, lda, b, c);
        else if (m == 2)
            cob_neon_dot_lanes(2, n, k, a, lda, b, c);
        else
            cob_neon_dot_lanes(1, n, k, a, lda, b, c);
    } else {
        if (m == 4)
            cob_neon_dot_pairs(4, n, k, a, lda, b, c);
        else if (m == 3)
            cob_neon_dot_pairs(3, n, k, a, lda, b, c);
        else if (m == 2)
            cob_neon_dot_pairs(2, n, k, a, lda, b, c);
        else if (n == 2)
            cob_neon_dot_lanes(1, 2, k, a, lda, b, c);
        else
            cob_neon_dot_pairs(1, 4, k, a, lda, b, c);
    }
}

static void cob_neon_deep_dots(int m, int n, size_t k, const float *a, size_t lda, const float *b,
                               float *c)
{
    if (n == 1)
        cob_neon_dot_rows(m, 1, k, a, lda, b, c);
    else if (n == 2)
        cob_neon_dot_rows(m, 2, k, a, lda, b, c);
    else if (n == 3)
        cob_neon_dot_rows(m, 3, k, a, lda, b, c);
    else
        cob_neon_dot_rows(m, 4, k, a, lda, b, c);
}
#undef COB_DEEP_INLINE
