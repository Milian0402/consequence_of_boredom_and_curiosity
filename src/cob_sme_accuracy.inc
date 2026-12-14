/* Check the input before choosing the reduction order. A short linear
   chain and the one-column dot tiles have different error budgets. See
   tools/apple-pairs/chains.py for the cutoffs with unit-bounded inputs. */
static inline int cob_sme_dot_column(int n)
{
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
    return n == 1;
#else
    (void)n;
    return 0;
#endif
}

static int cob_sme_check_depth(int n, int k)
{
    return k >= (cob_sme_dot_column(n) ? COB_SME_COLUMN_SCAN : COB_SME_DOT_SCAN);
}

static enum cob_dot_pattern cob_sme_sample_pattern(int m, int n, int k, const float *a, int lda,
                                                   const float *b, int ldb)
{
    /* For 64 parallel chains of at most 64 terms the run checks below
       are usually enough. Sampling pairs can dominate the vector cost. */
    if (cob_sme_dot_column(n) && k < 4096) return COB_DOTS_MIXED;
    if (k < 512) return cob_sample_dots(m, n, k, a, lda, b, ldb, 2, 16, 1);
    if (k < 1536) return cob_sample_dots(m, n, k, a, lda, b, ldb, 4, 16, 1);
    /* Retain the depth coverage on small outputs but sample fewer
       row/column pairs to bound setup relative to the product. Use all
       sixteen columns for the long vector kernels that inspect blocks. */
    const int wide_vector = m <= 4 && n >= 128 && k >= 2048;
    if (!wide_vector && (m < 16 || n < 64 || (size_t)m * n <= 65536))
        return cob_sample_dots(m, n, k, a, lda, b, ldb, 4, 64, 1);
    return cob_sample_dots(m, n, k, a, lda, b, ldb, 16, 64, 1);
}

/* Short runs with one or two magnitudes can reveal a repeated input
   even when most lines look ordinary. Also check for a recurring
   magnitude, a narrow range, or signs that repeat every four terms. */
enum cob_sme_run { COB_RUN_NONE, COB_RUN_SIGN, COB_RUN_LOW_VARIATION };
enum { COB_SIGN_DEPTH = 2048, COB_SIGN_RUN = 32, COB_CYCLE_LIMIT = 512 };

static inline int cob_sme_row_repeat(const float *row)
{
    const float32x4_t v = vabsq_f32(vld1q_f32(row));
    float32x4_t lo = vdupq_n_f32(vminvq_f32(v)), hi = vdupq_n_f32(vmaxvq_f32(v));
    return vminvq_u32(vorrq_u32(vceqq_f32(v, lo), vceqq_f32(v, hi))) != 0;
}

static enum cob_sme_run cob_sme_row_run(const float *a, size_t lda, size_t m, size_t k)
{
    const size_t count = k >= 1024 ? COB_SIGN_RUN : 8;
    const float ratio = k >= COB_SIGN_DEPTH ? .4f : .75f;
    enum cob_sme_run hit = COB_RUN_NONE;
    for (size_t i = 0; i < m; ++i) {
        const float *row = a + i * lda;
        if (cob_sme_row_repeat(row + 1) || cob_sme_row_repeat(row + k - 5))
            return COB_RUN_LOW_VARIATION;
        /* A long plateau can start after the first few terms and
           cancel against a second one before the end. */
        for (size_t p = 128; p + 4 <= k; p += 256)
            if (cob_sme_row_repeat(row + p)) return COB_RUN_LOW_VARIATION;
        if (k >= 1024 && cob_sme_row_repeat(row + (k / 2) - 2)) return COB_RUN_LOW_VARIATION;
        float32x4_t bottom = vld1q_f32(row), top = bottom;
        const float32x4_t start = vdupq_n_f32(__builtin_fabsf(row[1]));
        uint32x4_t repeated = vdupq_n_u32(0);
        float32x4_t lo = vabsq_f32(bottom), hi = lo;
        for (size_t p = 4; p < count; p += 4) {
            float32x4_t v = vld1q_f32(row + p);
            repeated = vorrq_u32(repeated, vceqq_f32(start, vabsq_f32(v)));
            bottom = vminq_f32(bottom, v);
            top = vmaxq_f32(top, v);
            lo = vminq_f32(lo, vabsq_f32(v));
            hi = vmaxq_f32(hi, vabsq_f32(v));
        }
        if (vmaxvq_u32(repeated) || vminvq_f32(lo) >= ratio * vmaxvq_f32(hi))
            return COB_RUN_LOW_VARIATION;
        /* Position p and p + 4 accumulate into the same lane. */
        if (k >= COB_SIGN_DEPTH && vminvq_u32(vorrq_u32(vcgezq_f32(bottom), vclezq_f32(top))))
            hit = COB_RUN_SIGN;
    }
    return hit;
}

static inline float32x4_t cob_sme_peek(const float *p, int single)
{
    return single ? vld1q_dup_f32(p) : vld1q_f32(p);
}

static inline uint32x4_t cob_sme_column_repeat(const float *b, size_t ldb, int single)
{
    const float32x4_t x = vabsq_f32(cob_sme_peek(b, single));
    const float32x4_t y = vabsq_f32(cob_sme_peek(b + ldb, single));
    const float32x4_t z = vabsq_f32(cob_sme_peek(b + 2 * ldb, single));
    const float32x4_t w = vabsq_f32(cob_sme_peek(b + 3 * ldb, single));
    /* If the first two are equal, one more match suffices. Otherwise
       both remaining magnitudes must occur in the first two. */
    const uint32x4_t same = vceqq_f32(x, y), xz = vceqq_f32(x, z), xw = vceqq_f32(x, w);
    const uint32x4_t a = vorrq_u32(vorrq_u32(xz, xw), vceqq_f32(z, w));
    const uint32x4_t c = vandq_u32(vorrq_u32(xz, vceqq_f32(y, z)), vorrq_u32(xw, vceqq_f32(y, w)));
    return vbslq_u32(same, a, c);
}

static inline enum cob_sme_run cob_sme_column_groups(const float *b, size_t ldb, size_t n, size_t k,
                                                     size_t step)
{
    const size_t count = k >= 1024 ? COB_SIGN_RUN : 8;
    const float ratio = k >= COB_SIGN_DEPTH ? .4f : .75f;
    uint32x4_t repeat = vdupq_n_u32(0), signed_run = repeat;
    const int single = step == 1;
    for (size_t j = 0; j < n; j += step) {
        /* Overlap the last complete group. All reads stay in the row. */
        const float *col = b + (j + step <= n ? j : n - step);
        repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + ldb, ldb, single));
        repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + (k - 5) * ldb, ldb, single));
        for (size_t p = 128; p + 4 <= k; p += 256)
            repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + p * ldb, ldb, single));
        if (k >= 1024)
            repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + (k / 2 - 2) * ldb, ldb, single));
        const float32x4_t start = vabsq_f32(cob_sme_peek(col + ldb, single));
        uint32x4_t changed = vdupq_n_u32(0);
        float32x4_t lo = vabsq_f32(cob_sme_peek(col, single)), hi = lo;
        for (size_t p = 1; p < count; ++p) {
            float32x4_t v = cob_sme_peek(col + p * ldb, single);
            if (p >= 4) {
                repeat = vorrq_u32(repeat, vceqq_f32(start, vabsq_f32(v)));
                /* The top bit records a sign change at a lag of four. */
                float32x4_t prev = cob_sme_peek(col + (p - 4) * ldb, single);
                changed = vorrq_u32(
                    changed, veorq_u32(vreinterpretq_u32_f32(v), vreinterpretq_u32_f32(prev)));
            }
            lo = vminq_f32(lo, vabsq_f32(v));
            hi = vmaxq_f32(hi, vabsq_f32(v));
        }
        if (k >= COB_SIGN_DEPTH)
            signed_run = vorrq_u32(signed_run, vcgezq_s32(vreinterpretq_s32_u32(changed)));
        repeat = vorrq_u32(repeat, vcgeq_f32(lo, vmulq_n_f32(hi, ratio)));
    }
    if (vmaxvq_u32(repeat)) return COB_RUN_LOW_VARIATION;
    return vmaxvq_u32(signed_run) ? COB_RUN_SIGN : COB_RUN_NONE;
}

static enum cob_sme_run cob_sme_column_run(const float *b, size_t ldb, size_t n, size_t k)
{
    if (n == 1 && ldb == 1) return cob_sme_row_run(b, k, 1, k);
    if (n < 4) return cob_sme_column_groups(b, ldb, n, k, 1);
    return cob_sme_column_groups(b, ldb, n, k, 4);
}

/* On a strongly correlated input, a repeated block of terms can make
   many consecutive partial sums round the same way. Look for its first
   two magnitudes again at a distance of up to one 512-term slab. */
static int cob_sme_cycle(size_t m, size_t n, const float *a, size_t lda, const float *b, size_t ldb)
{
    for (size_t i = 0; i < m; ++i) {
        const float *line = a + i * lda + 1;
        float32x4_t x = vdupq_n_f32(__builtin_fabsf(line[0])),
                    y = vdupq_n_f32(__builtin_fabsf(line[1]));
        uint32x4_t same = vdupq_n_u32(0);
        for (size_t p = 4; p <= COB_CYCLE_LIMIT; p += 4) {
            uint32x4_t first = vceqq_f32(x, vabsq_f32(vld1q_f32(line + p)));
            uint32x4_t next = vceqq_f32(y, vabsq_f32(vld1q_f32(line + p + 1)));
            same = vorrq_u32(same, vandq_u32(first, next));
        }
        if (vmaxvq_u32(same)) return 1;
    }
    const size_t step = n < 4 ? 1 : 4;
    for (size_t j = 0; j < n; j += step) {
        const float *col = b + ldb + (j + step <= n ? j : n - step);
        float32x4_t x = vabsq_f32(cob_sme_peek(col, step == 1));
        float32x4_t y = vabsq_f32(cob_sme_peek(col + ldb, step == 1));
        uint32x4_t same = vdupq_n_u32(0);
        float32x4_t v = vabsq_f32(cob_sme_peek(col + 4 * ldb, step == 1));
        for (size_t p = 4; p <= COB_CYCLE_LIMIT; ++p) {
            float32x4_t next = vabsq_f32(cob_sme_peek(col + (p + 1) * ldb, step == 1));
            same = vorrq_u32(same, vandq_u32(vceqq_f32(x, v), vceqq_f32(y, next)));
            v = next;
        }
        if (vmaxvq_u32(same)) return 1;
    }
    return 0;
}

/* Check the cheaper side first. A sign run by itself only needs shorter
   reductions. Low variation in either operand calls for wider sums if
   the other side is also suspect or the sampled dots are correlated. */
static enum cob_dot_pattern cob_sme_input_pattern(int m, int n, int k, const float *a, int lda,
                                                  const float *b, int ldb)
{
    /* Under the unit-input assumption a prefix of half-sized terms
       delays the first high-error additions in a linear FMA chain.
       Check all columns before skipping the general input checks. */
    if (k >= COB_SME_DOT_SCAN && k < COB_SME_DOT_SCAN + 8 * 7 && m >= 64 && n >= 64 &&
        (size_t)n <= 2 * (size_t)m && ldb == n && vmaxvq_f32(vabsq_f32(vld1q_f32(b))) <= .5f) {
        size_t rows = 16 * (1 + (k - COB_SME_DOT_SCAN) / 7);
        if (cob_sme_half_prefix(b, rows * n)) return COB_DOTS_MIXED;
    }
    enum cob_dot_pattern result = cob_sme_sample_pattern(m, n, k, a, lda, b, ldb);
    if (result == COB_DOTS_PARALLEL || result == COB_DOTS_SPARSE) return result;
    const int left = (m <= 2 && n > 1) || (size_t)n > 2 * (size_t)m;
    enum cob_sme_run x = left ? cob_sme_row_run(a, lda, m, k) : cob_sme_column_run(b, ldb, n, k);
    if (!x && result == COB_DOTS_MIXED) return result;
    if (x == COB_RUN_LOW_VARIATION && result == COB_DOTS_COHERENT) return COB_DOTS_PARALLEL;
    enum cob_sme_run y = left ? cob_sme_column_run(b, ldb, n, k) : cob_sme_row_run(a, lda, m, k);
    if (!y && result == COB_DOTS_MIXED) return result;
    if (x == COB_RUN_LOW_VARIATION || y == COB_RUN_LOW_VARIATION) return COB_DOTS_PARALLEL;
    if (k >= COB_SIGN_DEPTH && cob_sme_cycle(m, n, a, lda, b, ldb)) return COB_DOTS_PARALLEL;
    return COB_DOTS_COHERENT;
}

/* The input check has already ruled out the ordinary path. If workspace
   is unavailable, finish the multiply with a bounded stack buffer. Use
   full-width sums even when a partial product was written before failure. */
static int cob_sme_without_workspace(int m, int n, int k, const float *a, int lda, const float *b,
                                     int ldb, float *c, int ldc)
{
    for (size_t i = 0; i < (size_t)m; ++i) {
        for (size_t j = 0; j < (size_t)n; j += 64) {
            double sum[64] = {0};
            const int width = cob_min_i32(64, n - (int)j);
            for (size_t t = 0; t < (size_t)k; ++t) {
                const double x = a[i * lda + t];
                const float *row = b + t * ldb + j;
                for (int col = 0; col < width; ++col) sum[col] += x * row[col];
            }
            for (int col = 0; col < width; ++col) c[i * ldc + j + col] = (float)sum[col];
        }
    }
    return 1;
}

/* Large, similarly directed rows and columns amplify absolute rounding
   error, especially in Strassen's sums. Keep the classical reduction for
   those inputs. For long reductions bound the number of FP32 additions
   between FP64 updates and cap the partial-sum array at 4 MiB. */
static int cob_sme_coherent_product(int m, int n, int k, const float *a, int lda, const float *b,
                                    int ldb, float *c, int ldc, enum cob_dot_pattern pattern)
{
    if (pattern == COB_DOTS_MIXED) return 0;
    const int widen = pattern == COB_DOTS_PARALLEL || pattern == COB_DOTS_SPARSE;
    if (widen) {
        int f64 = 0;
        size_t size = sizeof(f64);
        if (!sysctlbyname("hw.optional.arm.FEAT_SME_F64F64", &f64, &size, NULL, 0) && f64 &&
            cob_sgemm_sme_wide(m, n, k, a, lda, b, ldb, c, ldc, 0))
            return 1;
    } else if (k <= 8192 && m > 16 && n > 1) {
        if (k <= 512) return 0;
        return cob_sgemm_sme_classical(m, n, k, a, lda, b, ldb, c, ldc, 512) ||
               cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
    }

    /* Keep short products inside one streaming region. Reuse the
       packed operands and reduce the group length at greater depths. */
    if (!widen && m >= 16 && n >= 64 && k > 8192 && k <= 65536) {
        const int slab = k <= 24576 ? 256 : (k <= 32768 ? 192 : 64);
        if (cob_sgemm_sme_wide(m, n, k, a, lda, b, ldb, c, ldc, slab)) return 1;
    }

    const int mc = cob_min_i32(m, 512), nc = cob_min_i32(n, 1024);
    /* The one-column kernel already reduces multiple independent sums. */
    int kc = 512;
    if (widen)
        kc = 8;
    else if (cob_sme_dot_column(n))
        kc = 1024;
    else if (n == 1)
        kc = 64;
    else if (k >= 32768)
        kc = 64;
    else if (k > 8192)
        kc = 128;
    double *sum = cob_aligned_alloc(128, (size_t)mc * nc * sizeof(*sum));
    if (!sum) return cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
    for (size_t i = 0; i < (size_t)m; i += mc) {
        const int rows = cob_min_i32(mc, m - (int)i);
        for (size_t j = 0; j < (size_t)n; j += nc) {
            const int cols = cob_min_i32(nc, n - (int)j);
            float *out = c + i * ldc + j;
            memset(sum, 0, (size_t)rows * cols * sizeof(*sum));
            for (size_t p = 0; p < (size_t)k; p += kc) {
                const int depth = cob_min_i32(kc, k - (int)p);
                const float *left = a + i * lda + p, *right = b + p * ldb + j;
                int done = 0;
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
                if (cols == 1)
                    done = cob_sgemm_sme_one_column(rows, depth, left, lda, right, ldb, out, ldc);
                else if (rows <= COB_SKINNY_GEMM_MAX_ROWS)
                    done =
                        cob_sgemm_sme_few_rows(rows, cols, depth, left, lda, right, ldb, out, ldc);
#endif
                if (!done && !cob_sgemm_sme_classical(rows, cols, depth, left, lda, right, ldb, out,
                                                      ldc, 1024)) {
                    free(sum);
                    return cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
                }
                for (int r = 0; r < rows; ++r)
                    for (int x = 0; x < cols; ++x) sum[r * cols + x] += out[(size_t)r * ldc + x];
            }
            for (int r = 0; r < rows; ++r)
                for (int x = 0; x < cols; ++x) out[(size_t)r * ldc + x] = (float)sum[r * cols + x];
        }
    }
    free(sum);
    return 1;
}

/* A single large dot can be the only correlated pair, even if both
   inputs contain a good mix of signs and magnitudes. Inspect long
   products once more after the ordinary path. This magnitude threshold
   is a risk estimate for unit-scale inputs, not an error guarantee. */
enum { COB_SME_RESULT_DEPTH = 4096 };

static inline int cob_sme_over(const float *out, size_t count, float bound)
{
    size_t i = 0;
    float32x4_t a = vdupq_n_f32(0.f), b = a, c = a, d = a;
    for (; i + 16 <= count; i += 16) {
        float32x4x4_t v = vld1q_f32_x4(out + i);
        a = vmaxnmq_f32(a, vabsq_f32(v.val[0]));
        b = vmaxnmq_f32(b, vabsq_f32(v.val[1]));
        c = vmaxnmq_f32(c, vabsq_f32(v.val[2]));
        d = vmaxnmq_f32(d, vabsq_f32(v.val[3]));
    }
    if (vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))) >= bound) return 1;
    for (; i < count; ++i)
        if (__builtin_fabsf(out[i]) >= bound) return 1;
    return 0;
}

static void cob_sme_repair_tile(size_t m, size_t n, size_t k, const float *a, int lda,
                                const float *b, int ldb, float *c, int ldc, float bound)
{
    /* A few isolated entries cost less as FP64 dots. If they cluster
       together, redo only their tile and leave other tiles untouched. */
    size_t left = 2 + m * n / 2048;
    for (size_t i = 0; i < m; ++i) {
        float *out = c + i * ldc;
        if (!cob_sme_over(out, n, bound)) continue;
        for (size_t j = 0; j < n; ++j) {
            if (!(__builtin_fabsf(out[j]) >= bound)) continue;
            if (!left) {
                cob_sme_coherent_product((int)m, (int)n, (int)k, a, lda, b, ldb, c, ldc,
                                         COB_DOTS_PARALLEL);
                return;
            }
            --left;
            double sum = 0.;
            for (size_t t = 0; t < k; ++t) sum += (double)a[i * lda + t] * b[t * ldb + j];
            out[j] = (float)sum;
        }
    }
}

static void cob_sme_check_large(int m, int n, int k, const float *a, int lda, const float *b,
                                int ldb, float *c, int ldc)
{
    /* Typical magnitudes also rise with depth on mixed-sign inputs. */
    const float bound = k <= 16384 ? 256.f : (k <= 32768 ? 384.f : 512.f);
    if (n == ldc && !cob_sme_over(c, (size_t)m * n, bound)) return;
    for (size_t i = 0; i < (size_t)m; i += 128) {
        const int rows = cob_min_i32(128, m - (int)i);
        for (size_t j = 0; j < (size_t)n; j += 256) {
            const int cols = cob_min_i32(256, n - (int)j);
            cob_sme_repair_tile(rows, cols, k, a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc,
                                bound);
        }
    }
}
