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
    if (cob_neon_aligned_tile(m, n, k)) return 1;
    if (m < 1 || n < 2 || k < 1 || m > 64 || n > 64 || k > 128) return 0;
    const int cost = ((m + 3) & ~3) * ((n + 3) & ~3) * k;
    return cost <= (k <= 4 ? 8192 : (k <= 8 ? 4096 : 2048));
}

static __attribute__((always_inline)) inline void cob_neon_tile(int regular, int rows, int groups,
                                                                int k, const float *a, int lda,
                                                                const float *b, int ldb, float *c,
                                                                int ldc)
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

static __attribute__((always_inline)) inline void cob_neon_strip(int groups, int m, int k,
                                                                 const float *a, int lda,
                                                                 const float *b, int ldb, float *c,
                                                                 int ldc)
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
static inline __attribute__((always_inline)) void cob_neon_pair_tile(int rows, int n, int k,
                                                                     const float *a, int lda,
                                                                     const float *b, int ldb,
                                                                     float *c, int ldc)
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
static inline __attribute__((always_inline)) void cob_neon_pair(int m, int n, int k, const float *a,
                                                                int lda, const float *b, int ldb,
                                                                float *c, int ldc)
{
    int i = 0;
    for (; i + 8 <= m; i += 8)
        cob_neon_pair_tile(8, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
    for (; i < m; ++i)
        cob_neon_pair_tile(1, n, k, a + (size_t)i * lda, lda, b, ldb, c + (size_t)i * ldc, ldc);
}

static __attribute__((always_inline)) inline void cob_neon_shallow(int groups, int m, int k,
                                                                   const float *a, int lda,
                                                                   const float *b, int ldb,
                                                                   float *c, int ldc)
{
    float32x4_t right[4][4];
#pragma clang loop unroll(full)
    for (int p = 0; p < k; ++p)
        for (int x = 0; x < groups; ++x) right[p][x] = vld1q_f32(b + (size_t)p * ldb + 4 * x);
    for (int i = 0; i < m; ++i) {
        float32x4_t sum[4];
        const float *row = a + (size_t)i * lda;
        for (int x = 0; x < groups; ++x) sum[x] = vmulq_n_f32(right[0][x], row[0]);
#pragma clang loop unroll(full)
        for (int p = 1; p < k; ++p)
            for (int x = 0; x < groups; ++x) sum[x] = vfmaq_n_f32(sum[x], right[p][x], row[p]);
        for (int x = 0; x < groups; ++x) vst1q_f32(c + (size_t)i * ldc + 4 * x, sum[x]);
    }
}
static __attribute__((always_inline)) inline void cob_neon_shallow_strip(int m, int n, int k,
                                                                         const float *a, int lda,
                                                                         const float *b, int ldb,
                                                                         float *c, int ldc)
{
    int j = 0;
    for (; j + 16 <= n; j += 16) cob_neon_shallow(4, m, k, a, lda, b + j, ldb, c + j, ldc);
    if (n - j >= 8) {
        cob_neon_shallow(2, m, k, a, lda, b + j, ldb, c + j, ldc);
        j += 8;
    }
    if (n - j >= 4) {
        cob_neon_shallow(1, m, k, a, lda, b + j, ldb, c + j, ldc);
        j += 4;
    }
    if (j < n) cob_neon_shallow(1, m, k, a, lda, b + n - 4, ldb, c + n - 4, ldc);
}

static void cob_neon_tiny(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                          float *c, int ldc)
{
    if (n == 2) {
        cob_neon_pair(m, 2, k, a, lda, b, ldb, c, ldc);
        return;
    }
    if (n == 3) {
        cob_neon_pair(m, 3, k, a, lda, b, ldb, c, ldc);
        return;
    }
    switch (k) {
    case 1:
        cob_neon_shallow_strip(m, n, 1, a, lda, b, ldb, c, ldc);
        return;
    case 2:
        cob_neon_shallow_strip(m, n, 2, a, lda, b, ldb, c, ldc);
        return;
    case 3:
        cob_neon_shallow_strip(m, n, 3, a, lda, b, ldb, c, ldc);
        return;
    case 4:
        cob_neon_shallow_strip(m, n, 4, a, lda, b, ldb, c, ldc);
        return;
    }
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
