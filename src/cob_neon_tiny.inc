/* The smallest products fit in NEON registers. Use an eight by eight
   tile for aligned shapes, and account for work repeated by a partial
   four-row or four-column group when comparing against SME setup. */
static int cob_neon_aligned_tile(int m, int n, int k)
{
    return m >= 8 && m <= 32 && n >= 8 && n <= 32 && k >= 4 && k <= 64 && ((m | n) & 7) == 0 &&
           k % 4 == 0 && m * n * k <= 4096;
}

static int cob_neon_tiny_shape(int m, int n, int k)
{
    if (m < 1 || n < 1 || k < 1 || m > 65536) return 0;
    if (n == 1) return k < 64;
    /* Keep a short strip of B live while advancing down A. The cost
       of the strip depends on its width and depth, not the row count. */
    if (n <= 4 && k <= 32) return 1;
    if (n <= 8 && (k <= 16 || (m > 32 && k <= 24))) return 1;
    if (n <= 12 && k <= 16 && (m > 64 || k <= 10)) return 1;
    if (n <= 16 && k <= 8) return 1;
    if (cob_neon_aligned_tile(m, n, k)) return 1;
    if (m > 64 || n > 64 || k > 128) return 0;
    const int cost = ((m + 3) & ~3) * ((n + 3) & ~3) * k;
    return cost <= (k <= 4 ? 8192 : (k <= 8 ? 4096 : 2048));
}

/* Debug builds otherwise reserve separate stack storage for every
   possible depth in the dispatch switch. */
#if defined(__OPTIMIZE__)
#define COB_NEON_TINY_INLINE static inline __attribute__((always_inline))
#else
#define COB_NEON_TINY_INLINE static inline
#endif

COB_NEON_TINY_INLINE void cob_neon_tile(int regular, int rows, int groups, int k, const float *a,
                                        int lda, const float *b, int ldb, float *c, int ldc)
{
    float32x4_t sum[8][2];
    for (int r = 0; r < rows; ++r)
        for (int x = 0; x < groups; ++x) sum[r][x] = vdupq_n_f32(0.f);
    int p = 0;
#pragma clang loop unroll(disable)
    for (; regular ? p < k : p + 4 <= k; p += 4) {
        float32x4_t lhs[8];
        for (int r = 0; r < rows; ++r) lhs[r] = vld1q_f32(a + (size_t)r * lda + p);
#pragma clang loop unroll(full)
        for (int d = 0; d < 4; ++d) {
            for (int x = 0; x < groups; ++x) {
                const float32x4_t rhs = vld1q_f32(b + (size_t)(p + d) * ldb + 4 * x);
                for (int r = 0; r < rows; ++r) sum[r][x] = vfmaq_n_f32(sum[r][x], rhs, lhs[r][d]);
            }
        }
    }
    if (!regular)
        for (; p < k; ++p) {
            for (int x = 0; x < groups; ++x) {
                const float32x4_t rhs = vld1q_f32(b + (size_t)p * ldb + 4 * x);
                for (int r = 0; r < rows; ++r)
                    sum[r][x] = vfmaq_n_f32(sum[r][x], rhs, a[(size_t)r * lda + p]);
            }
        }
    for (int r = 0; r < rows; ++r)
        for (int x = 0; x < groups; ++x) vst1q_f32(c + (size_t)r * ldc + 4 * x, sum[r][x]);
}

COB_NEON_TINY_INLINE void cob_neon_strip(int groups, int m, int k, const float *a, int lda,
                                         const float *b, int ldb, float *c, int ldc)
{
    if (m < 4) {
        for (int i = 0; i < m; ++i)
            cob_neon_tile(0, 1, groups, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc,
                          ldc);
        return;
    }
    int i = 0;
    for (; i + 8 <= m; i += 8)
        cob_neon_tile(0, 8, groups, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
    if (i == m) return;
    if (m - i <= 4 || m < 8) {
        if (i + 4 < m) cob_neon_tile(0, 4, groups, k, a, lda, b, ldb, c, ldc);
        cob_neon_tile(0, 4, groups, k, a + (size_t)(m - 4) * lda, lda, b, ldb,
                      c + (size_t)(m - 4) * ldc, ldc);
    } else {
        cob_neon_tile(0, 8, groups, k, a + (size_t)(m - 8) * lda, lda, b, ldb,
                      c + (size_t)(m - 8) * ldc, ldc);
    }
}

/* When only two or three columns are live, load two at a time
   from opposite ends of the row. The middle entry may be written twice. */
COB_NEON_TINY_INLINE void cob_neon_pair_tile(int rows, int n, int k, const float *a, int lda,
                                             const float *b, int ldb, float *c, int ldc)
{
    float32x2_t s0[8], s1[8];
    for (int r = 0; r < rows; ++r) s0[r] = s1[r] = vdup_n_f32(0.f);
    for (int p = 0; p < k; ++p) {
        const float *y = b + (size_t)p * ldb;
        const float32x2_t v = vld1_f32(y);
        const float32x2_t w = vld1_f32(y + n - 2);
        for (int r = 0; r < rows; ++r) {
            const float x = a[(size_t)r * lda + p];
            s0[r] = vfma_n_f32(s0[r], v, x);
            if (n == 3) s1[r] = vfma_n_f32(s1[r], w, x);
        }
    }
    for (int r = 0; r < rows; ++r) {
        float *y = c + (size_t)r * ldc;
        vst1_f32(y, s0[r]);
        if (n == 3) vst1_f32(y + 1, s1[r]);
    }
}
COB_NEON_TINY_INLINE void cob_neon_pair(int m, int n, int k, const float *a, int lda,
                                        const float *b, int ldb, float *c, int ldc)
{
    int i = 0;
    for (; i + 8 <= m; i += 8)
        cob_neon_pair_tile(8, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
    for (; i < m; ++i)
        cob_neon_pair_tile(1, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
}

COB_NEON_TINY_INLINE void cob_neon_shallow(int groups, int m, int k, const float *a, int lda,
                                           const float *b, int ldb, float *c, int ldc)
{
    float32x4_t right[32];
#pragma clang loop unroll(full)
    for (int p = 0; p < k; ++p)
        for (int x = 0; x < groups; ++x)
            right[p * groups + x] = vld1q_f32(b + (size_t)p * ldb + 4 * x);
    for (int i = 0; i < m; ++i) {
        float32x4_t sum[4];
        const float *row = a + (size_t)i * lda;
        if (k < 4) {
            /* Neither the three-element row nor a final column strip
               requires padding past the user's allocation. */
            float32x2_t left = k == 2 ? vld1_f32(row) : vdup_n_f32(0.f);
#pragma clang loop unroll(full)
            for (int p = 0; p < k; ++p) {
                float value = k == 2 ? left[p] : row[p];
                for (int x = 0; x < groups; ++x) {
                    if (!p)
                        sum[x] = vmulq_n_f32(right[p * groups + x], value);
                    else
                        sum[x] = vfmaq_n_f32(sum[x], right[p * groups + x], value);
                }
            }
        } else {
            /* Overlap the last complete vector on a short final group.
               Each term still contributes to the sum exactly once. */
#pragma clang loop unroll(full)
            for (int h = 0; h < k; h += 4) {
                const int start = h + 4 <= k ? h : k - 4;
                const float32x4_t left = vld1q_f32(row + start);
                for (int p = h; p < k && p < h + 4; ++p) {
                    const float value = left[p - start];
                    for (int x = 0; x < groups; ++x) {
                        if (!p)
                            sum[x] = vmulq_n_f32(right[p * groups + x], value);
                        else
                            sum[x] = vfmaq_n_f32(sum[x], right[p * groups + x], value);
                    }
                }
            }
        }
        for (int x = 0; x < groups; ++x) vst1q_f32(c + (size_t)i * ldc + 4 * x, sum[x]);
    }
}
COB_NEON_TINY_INLINE void cob_neon_shallow_strip(int m, int n, int k, const float *a, int lda,
                                                 const float *b, int ldb, float *c, int ldc)
{
    /* Read the middle element twice, so both two-lane stores stay inside C. */
    if (n == 3) {
        float32x4_t right[32];
        for (int p = 0; p < k; ++p) {
            const float *row = b + (size_t)p * ldb;
            float32x2_t y = vld1_f32(row);
            right[p] = vcombine_f32(y, vld1_f32(row + 1));
        }
        for (int i = 0; i < m; ++i) {
            const float *row = a + (size_t)i * lda;
            float32x4_t sum = vmulq_n_f32(right[0], row[0]);
            for (int p = 1; p < k; ++p) sum = vfmaq_n_f32(sum, right[p], row[p]);
            float *target = c + (size_t)i * ldc;
            vst1_f32(target, vget_low_f32(sum));
            vst1_f32(target + 1, vget_high_f32(sum));
        }
        return;
    }
    if (n == 2) {
        float32x2_t right[32];
        for (int p = 0; p < k; ++p) right[p] = vld1_f32(b + (size_t)p * ldb);
        for (int i = 0; i < m; ++i) {
            const float *row = a + (size_t)i * lda;
            float32x2_t sum = vmul_n_f32(right[0], row[0]);
            for (int p = 1; p < k; ++p) sum = vfma_n_f32(sum, right[p], row[p]);
            vst1_f32(c + (size_t)i * ldc, sum);
        }
        return;
    }
    int j = 0;
    /* The depth is constant here. Stage at most 32 four-lane
       vectors from B across a full strip. */
    if (k <= 4) {
        for (; j + 16 <= n; j += 16) cob_neon_shallow(4, m, k, a, lda, b + j, ldb, c + j, ldc);
    }
    if (k <= 12) {
        while (n - j >= 8) {
            cob_neon_shallow(2, m, k, a, lda, b + j, ldb, c + j, ldc);
            j += 8;
        }
    }
    while (n - j >= 4) {
        cob_neon_shallow(1, m, k, a, lda, b + j, ldb, c + j, ldc);
        j += 4;
    }
    if (j < n) cob_neon_shallow(1, m, k, a, lda, b + n - 4, ldb, c + n - 4, ldc);
}

/* A one-column result reuses the same short vector for all rows.
   Overlap the last load and mask terms already in the sum. */
COB_NEON_TINY_INLINE void cob_neon_dot_strip(int rows, int groups, int k, const float *a, int lda,
                                             const float *b, float *c, int ldc)
{
    float32x4_t sum[8];
    int p = 0;
#pragma clang loop unroll(full)
    for (int q = 0; q < groups; q++) {
        const float32x4_t right = vld1q_f32(b + p);
        for (int i = 0; i < rows; i++) {
            const float32x4_t left = vld1q_f32(a + (size_t)i * lda + p);
            sum[i] = q ? vfmaq_f32(sum[i], left, right) : vmulq_f32(left, right);
        }
        p += 4;
    }
    if (p < k) {
        const uint32x4_t lane = {0, 1, 2, 3};
        const uint32x4_t keep = vcgeq_u32(lane, vdupq_n_u32(4 - (k - p)));
        const float32x4_t right = vbslq_f32(keep, vld1q_f32(b + k - 4), vdupq_n_f32(0.f));
        /* Mask both sides so a reused infinity cannot multiply a zero. */
        for (int i = 0; i < rows; i++) {
            const float32x4_t tail = vld1q_f32(a + (size_t)i * lda + k - 4);
            sum[i] = vfmaq_f32(sum[i], vbslq_f32(keep, tail, vdupq_n_f32(0.f)), right);
        }
    }
    if (rows == 8 && ldc == 1) {
        for (int i = 0; i < rows; i += 4) {
            float32x4_t x = vpaddq_f32(sum[i], sum[i + 1]), y = vpaddq_f32(sum[i + 2], sum[i + 3]);
            vst1q_f32(c + i, vpaddq_f32(x, y));
        }
    } else {
        for (int i = 0; i < rows; i++) c[(size_t)i * ldc] = vaddvq_f32(sum[i]);
    }
}
COB_NEON_TINY_INLINE void cob_neon_dot_block(int rows, int groups, int m, int k, const float *a,
                                             int lda, const float *b, float *c, int ldc)
{
    int i = 0;
    for (; i + rows <= m; i += rows)
        cob_neon_dot_strip(rows, groups, k, a + (size_t)i * lda, lda, b, c + (size_t)i * ldc, ldc);
    for (; i < m; i++)
        cob_neon_dot_strip(1, groups, k, a + (size_t)i * lda, lda, b, c + (size_t)i * ldc, ldc);
}
static void cob_neon_dot(int m, int k, const float *a, int lda, const float *b, int ldb, float *c,
                         int ldc)
{
    float copy[64];
    if (ldb != 1) {
        for (int i = 0; i < k; i++) copy[i] = b[(size_t)i * ldb];
        b = copy;
    }
    if (k < 4) {
        int i = 0;
        if (lda == k && ldc == 1) {
            if (k == 1)
                for (; i + 4 <= m; i += 4) vst1q_f32(c + i, vmulq_n_f32(vld1q_f32(a + i), b[0]));
            else if (k == 2)
                for (; i + 4 <= m; i += 4) {
                    float32x4x2_t left = vld2q_f32(a + (size_t)i * 2);
                    vst1q_f32(c + i,
                              vfmaq_n_f32(vmulq_n_f32(left.val[0], b[0]), left.val[1], b[1]));
                }
            else
                for (; i + 4 <= m; i += 4) {
                    float32x4x3_t left = vld3q_f32(a + (size_t)i * 3);
                    vst1q_f32(c + i, vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(left.val[0], b[0]),
                                                             left.val[1], b[1]),
                                                 left.val[2], b[2]));
                }
        }
        for (; i < m; i++) {
            float s = 0.f;
            for (int j = 0; j < k; j++) s += a[(size_t)i * lda + j] * b[j];
            c[(size_t)i * ldc] = s;
        }
        return;
    }
#define COB_FOUR_TERMS(g)                                                                          \
    case g:                                                                                        \
        cob_neon_dot_block(8, g, m, k, a, lda, b, c, ldc);                                         \
        return
    switch (k / 4) {
        COB_FOUR_TERMS(1);
        COB_FOUR_TERMS(2);
        COB_FOUR_TERMS(3);
        COB_FOUR_TERMS(4);
        COB_FOUR_TERMS(5);
        COB_FOUR_TERMS(6);
        COB_FOUR_TERMS(7);
        COB_FOUR_TERMS(8);
        COB_FOUR_TERMS(9);
        COB_FOUR_TERMS(10);
        COB_FOUR_TERMS(11);
        COB_FOUR_TERMS(12);
        COB_FOUR_TERMS(13);
        COB_FOUR_TERMS(14);
        COB_FOUR_TERMS(15);
    }
#undef COB_FOUR_TERMS
}

static void cob_neon_tiny(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                          float *c, int ldc)
{
    if (n == 1) {
        cob_neon_dot(m, k, a, lda, b, ldb, c, ldc);
        return;
    }
    if (n == 2 && (k > 32 || k == 1)) {
        cob_neon_pair(m, 2, k, a, lda, b, ldb, c, ldc);
        return;
    }
    if (n == 3 && k > 32) {
        cob_neon_pair(m, 3, k, a, lda, b, ldb, c, ldc);
        return;
    }
#define COB_SHALLOW(d)                                                                             \
    case d:                                                                                        \
        cob_neon_shallow_strip(m, n, d, a, lda, b, ldb, c, ldc);                                   \
        return
    if (k <= 16 || n <= 4 || (n <= 8 && m > 32 && k <= 24)) {
        switch (k) {
            COB_SHALLOW(1);
            COB_SHALLOW(2);
            COB_SHALLOW(3);
            COB_SHALLOW(4);
            COB_SHALLOW(5);
            COB_SHALLOW(6);
            COB_SHALLOW(7);
            COB_SHALLOW(8);
            COB_SHALLOW(9);
            COB_SHALLOW(10);
            COB_SHALLOW(11);
            COB_SHALLOW(12);
            COB_SHALLOW(13);
            COB_SHALLOW(14);
            COB_SHALLOW(15);
            COB_SHALLOW(16);
            COB_SHALLOW(17);
            COB_SHALLOW(18);
            COB_SHALLOW(19);
            COB_SHALLOW(20);
            COB_SHALLOW(21);
            COB_SHALLOW(22);
            COB_SHALLOW(23);
            COB_SHALLOW(24);
            COB_SHALLOW(25);
            COB_SHALLOW(26);
            COB_SHALLOW(27);
            COB_SHALLOW(28);
            COB_SHALLOW(29);
            COB_SHALLOW(30);
            COB_SHALLOW(31);
            COB_SHALLOW(32);
        }
    }
#undef COB_SHALLOW
    if (cob_neon_aligned_tile(m, n, k)) {
        for (int j = 0; j < n; j += 8)
            for (int i = 0; i < m; i += 8)
                cob_neon_tile(1, 8, 2, k, a + (size_t)i * lda, lda, b + j, ldb,
                              c + (size_t)i * ldc + j, ldc);
        return;
    }
    int j = 0;
    for (; j + 8 <= n; j += 8) cob_neon_strip(2, m, k, a, lda, b + j, ldb, c + j, ldc);
    if (j == n) return;
    if (n - j <= 4 || n < 8) {
        if (j + 4 < n) cob_neon_strip(1, m, k, a, lda, b, ldb, c, ldc);
        cob_neon_strip(1, m, k, a, lda, b + n - 4, ldb, c + n - 4, ldc);
    } else {
        cob_neon_strip(2, m, k, a, lda, b + n - 8, ldb, c + n - 8, ldc);
    }
}

#undef COB_NEON_TINY_INLINE
