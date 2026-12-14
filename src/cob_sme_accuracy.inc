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

static int cob_sme_check_shape(int m, int n, int k, int ldb, int ldc)
{
    if (k >= (cob_sme_dot_column(n) ? COB_SME_COLUMN_SCAN : COB_SME_DOT_SCAN)) return 1;
    /* For short compact products with few rows the dot tiles can
       already save a pass over B. Keep tiny cases on the vector path. */
    return m <= 16 && (n == 2 || n == 3) && ldb == n && ldc == n &&
           (k >= 128 || (k >= 64 && m >= 4));
}

/* A single output row cannot amortize building a table of samples
   for many different rows. Read eight adjacent columns of B once at
   each of the same 64 depth positions and keep the estimates in NEON.
   Only the classification uses these estimates. */
static enum cob_dot_pattern cob_sme_sample_vector(size_t n, size_t k, const float *a,
                                                  const float *b, size_t ldb)
{
    enum { groups = 2, width = groups * 4, samples = 64 };
    float aa = 0.f, abs_a = 0.f, prev = 0.f, prev2 = 0.f;
    float32x4_t bb[groups] = {0}, abs_b[groups] = {0}, dot[groups] = {0};
    float32x4_t overlap[groups] = {0}, partial[groups] = {0}, mass[groups] = {0};
    float32x4_t last[groups] = {0}, last2[groups] = {0};
    uint32x4_t repeats_b[groups] = {0};
    int repeats_a = 0;
    for (size_t t = 0; t < samples; ++t) {
        const uint32_t mix = (t + 1u) * UINT32_C(0x9e3779b9);
        const size_t p = t * k / samples + (((uint64_t)mix * (k / samples)) >> 32);
        const float x = a[p], ax = __builtin_fabsf(x);
        repeats_a += ax > 0.f && (ax == prev || ax == prev2);
        prev2 = prev;
        prev = ax;
        aa += x * x;
        abs_a += ax;
        const float *row = b + p * ldb + (n - width) / 2;
#pragma clang loop unroll(full)
        for (int q = 0; q < groups; ++q) {
            const float32x4_t y = vld1q_f32(row + q * 4), ay = vabsq_f32(y);
            const uint32x4_t match = vorrq_u32(vceqq_f32(ay, last[q]), vceqq_f32(ay, last2[q]));
            repeats_b[q] = vsubq_u32(repeats_b[q], vandq_u32(vcgtzq_f32(ay), match));
            last2[q] = last[q];
            last[q] = ay;
            bb[q] = vfmaq_f32(bb[q], y, y);
            abs_b[q] = vaddq_f32(abs_b[q], ay);
            dot[q] = vfmaq_n_f32(dot[q], y, x);
            if (k >= 4096) {
                overlap[q] = vfmaq_n_f32(overlap[q], ay, ax);
                if (t % 4 == 3) {
                    mass[q] = vaddq_f32(mass[q], vabdq_f32(dot[q], partial[q]));
                    partial[q] = dot[q];
                }
            }
        }
    }
    if (cob_heavy_repeats(repeats_a, aa)) return COB_DOTS_PARALLEL;
    int aligned = 0, hits = 0, parallel = 0, biased = 0, disjoint = 0, sparse = 0;
    for (int q = 0; q < groups; ++q) {
        for (int d = 0; d < 4; ++d) {
            if (cob_heavy_repeats(repeats_b[q][d], bb[q][d])) return COB_DOTS_PARALLEL;
            const float sq = dot[q][d] * dot[q][d], norms = aa * bb[q][d];
            const float l1 = abs_b[q][d] * abs_b[q][d];
            const int uniform =
                abs_a * abs_a > .92f * samples * aa && l1 > .92f * samples * bb[q][d];
            parallel += sq > .81f * norms || uniform || (repeats_a >= 12 && repeats_b[q][d] >= 12);
            sparse += l1 <= .20f * samples * bb[q][d];
            hits += sq > .25f * norms;
            aligned += sq > .0625f * norms || sq > .01f * samples * samples;
            if (k >= 4096) {
                disjoint += overlap[q][d] * overlap[q][d] < .0625f * norms;
                biased += mass[q][d] > .75f * overlap[q][d];
            }
        }
    }
    if (parallel >= 4) return COB_DOTS_PARALLEL;
    if (disjoint >= 4 || sparse * 2 >= width || abs_a * abs_a <= .20f * samples * aa)
        return COB_DOTS_SPARSE;
    if (biased >= 2 || hits >= 4 || (k >= 2048 && (aligned >= 3 || k > 32768)))
        return COB_DOTS_COHERENT;
    return COB_DOTS_MIXED;
}

static enum cob_dot_pattern cob_sme_sample_pattern(int m, int n, int k, const float *a, int lda,
                                                   const float *b, int ldb)
{
    /* For 64 parallel chains of at most 64 terms the run checks below
       are usually enough. Sampling pairs can dominate the vector cost. */
    if (cob_sme_dot_column(n) && k < 4096) return COB_DOTS_MIXED;
    if (m == 1 && n >= 128 && k >= 1536) return cob_sme_sample_vector(n, k, a, b, ldb);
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
   even when most lines look ordinary. Require at least two active terms
   so a zero-filled edge cannot trigger the wide kernel on its own.
   A prime step for interior probes varies the phase for periodic data. */
enum cob_sme_run { COB_RUN_NONE, COB_RUN_SIGN, COB_RUN_LOW_VARIATION };
enum {
    COB_SIGN_DEPTH = 2048,
    COB_SIGN_MIN = 768,
    COB_SHORT_RUN = 8,
    COB_SIGN_RUN = 32,
    COB_REPEAT_HITS = 3,
    COB_PROBE_START = 113,
    COB_PROBE_STEP = 241,
    COB_CYCLE_LIMIT = 512
};

static inline int cob_sme_row_repeat(const float *row)
{
    const float32x4_t v = vabsq_f32(vld1q_f32(row));
    float32x4_t lo = vdupq_n_f32(vminvq_f32(v)), hi = vdupq_n_f32(vmaxvq_f32(v));
    const uint32_t active = 0u - vaddvq_u32(vcgtzq_f32(v));
    return active >= 2 && vminvq_u32(vorrq_u32(vceqq_f32(v, lo), vceqq_f32(v, hi)));
}

/* A gradual drift can round like a run of identical terms without
   repeating any bit pattern. Allow a 1/16 spread across eight terms.
   A much tighter match on every other value is enough when intervening
   terms are unrelated or zero. */
static inline int cob_sme_row_plateau(const float *row)
{
    float32x4_t a = vabsq_f32(vld1q_f32(row)), b = vabsq_f32(vld1q_f32(row + 4));
    float32x4_t low = vminq_f32(a, b), high = vmaxq_f32(a, b);
    const float top8 = vmaxvq_f32(high);
    if (top8 > 0.f && vminvq_f32(low) >= top8 * .9375f) return 1;
    float32x2_t mi = vmin_f32(vget_low_f32(low), vget_high_f32(low));
    float32x2_t ma = vmax_f32(vget_low_f32(high), vget_high_f32(high));
    uint32x2_t match = vand_u32(vcgtz_f32(ma), vcge_f32(mi, vmul_n_f32(ma, .9995f)));
    /* The first four terms can already show a run with occasional
       zeros. Require three active terms to avoid treating padding as a
       constant signal. */
    const float top = vmaxvq_f32(a);
    const uint32x4_t near = vcgeq_f32(a, vdupq_n_f32(top * .9995f));
    const uint32x4_t zero = vceqzq_f32(a);
    const int run = top > 0.f && 0u - vaddvq_u32(near) >= 3 && vminvq_u32(vorrq_u32(near, zero));
    return run || vmaxv_u32(match) != 0;
}

static enum cob_sme_run cob_sme_row_run(const float *a, size_t lda, size_t m, size_t k)
{
    const size_t count = k >= COB_SIGN_MIN ? COB_SIGN_RUN : COB_SHORT_RUN;
    const float ratio = k >= COB_SIGN_DEPTH ? .4f : .95f;
    enum cob_sme_run hit = COB_RUN_NONE;
    for (size_t i = 0; i < m; ++i) {
        const float *row = a + i * lda;
        if (cob_sme_row_repeat(row + 1) || cob_sme_row_repeat(row + k - 5))
            return COB_RUN_LOW_VARIATION;
        /* First test four magnitudes. Two distinct values force a
           match at lag one or two. In positive FP32 encodings a
           .9995 ratio at either parity spans at most 16384 steps.
           A .9375 ratio across all terms spans at most 2^20 steps
           on both parities, including across a power of two. */
        uint32x4_t maybe = vdupq_n_u32(0);
        for (size_t p = COB_PROBE_START; p + 8 <= k; p += COB_PROBE_STEP) {
            const float32x4_t v = vabsq_f32(vld1q_f32(row + p));
            const uint32x4_t x = vreinterpretq_u32_f32(v);
            const uint32x4_t neighbor = vceqq_u32(x, vextq_u32(x, x, 1));
            const uint32x4_t alternate = vabdq_u32(x, vextq_u32(x, x, 2));
            const uint32x4_t close = vcltq_u32(alternate, vdupq_n_u32(16384));
            const uint32x4_t both = vmaxq_u32(alternate, vextq_u32(alternate, alternate, 1));
            const uint32x4_t narrow = vcleq_u32(both, vdupq_n_u32(1u << 20));
            maybe = vorrq_u32(maybe, vorrq_u32(vorrq_u32(close, narrow), neighbor));
        }
        if (vmaxvq_u32(maybe)) {
            for (size_t p = COB_PROBE_START; p + 8 <= k; p += COB_PROBE_STEP)
                if (cob_sme_row_repeat(row + p) || cob_sme_row_plateau(row + p))
                    return COB_RUN_LOW_VARIATION;
        }
        if (k >= 1024 && cob_sme_row_repeat(row + (k / 2) - 2)) return COB_RUN_LOW_VARIATION;

        float32x4_t bottom = vld1q_f32(row), top = bottom;
        /* Follow the largest of the first four values. A single match
           is common on quantized inputs. Count several recurrences instead. */
        const float32x4_t start = vdupq_n_f32(vmaxvq_f32(vabsq_f32(bottom)));
        uint32x4_t repeated = vdupq_n_u32(0);
        float32x4_t lo = vabsq_f32(bottom), hi = lo;
        for (size_t p = 4; p < count; p += 4) {
            float32x4_t v = vld1q_f32(row + p);
            repeated = vsubq_u32(repeated, vceqq_f32(start, vabsq_f32(v)));
            bottom = vminq_f32(bottom, v);
            top = vmaxq_f32(top, v);
            lo = vminq_f32(lo, vabsq_f32(v));
            hi = vmaxq_f32(hi, vabsq_f32(v));
        }
        const float peak = vmaxvq_f32(hi);
        if (peak == 0.f) continue;
        if ((vgetq_lane_f32(start, 0) > 0.f && vaddvq_u32(repeated) >= COB_REPEAT_HITS) ||
            vminvq_f32(lo) >= ratio * peak)
            return COB_RUN_LOW_VARIATION;
        /* Position p and p + 4 accumulate into the same lane. */
        if (k >= COB_SIGN_MIN && vminvq_u32(vorrq_u32(vcgezq_f32(bottom), vclezq_f32(top))))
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
    /* Three distinct magnitudes already rule out a two-value run. */
    if (!vmaxvq_u32(vorrq_u32(vceqq_f32(x, y), vorrq_u32(vceqq_f32(x, z), vceqq_f32(y, z)))))
        return vdupq_n_u32(0);
    /* If the first two are equal, one more match suffices. Otherwise
       both remaining magnitudes must occur in the first two. */
    const uint32x4_t same = vceqq_f32(x, y), xz = vceqq_f32(x, z), xw = vceqq_f32(x, w);
    const uint32x4_t a = vorrq_u32(vorrq_u32(xz, xw), vceqq_f32(z, w));
    const uint32x4_t c = vandq_u32(vorrq_u32(xz, vceqq_f32(y, z)), vorrq_u32(xw, vceqq_f32(y, w)));
    const uint32x4_t active =
        vsubq_u32(vdupq_n_u32(0), vaddq_u32(vaddq_u32(vcgtzq_f32(x), vcgtzq_f32(y)),
                                            vaddq_u32(vcgtzq_f32(z), vcgtzq_f32(w))));
    return vandq_u32(vcgeq_u32(active, vdupq_n_u32(2)), vbslq_u32(same, a, c));
}

static inline uint32x4_t cob_sme_column_plateau(const float *col, size_t ldb, int single)
{
    float32x4_t x = vabsq_f32(cob_sme_peek(col, single));
    float32x4_t y = vabsq_f32(cob_sme_peek(col + ldb, single));
    float32x4_t a = x, b = y;
    const float32x4_t z = vabsq_f32(cob_sme_peek(col + 2 * ldb, single));
    const float32x4_t w = vabsq_f32(cob_sme_peek(col + 3 * ldb, single));
    const float32x4_t peak = vmaxq_f32(vmaxq_f32(x, y), vmaxq_f32(z, w));
    const float32x4_t edge = vmulq_n_f32(peak, .9995f);
    const uint32x4_t n1 = vcgeq_f32(x, edge), n2 = vcgeq_f32(y, edge), n3 = vcgeq_f32(z, edge),
                     n4 = vcgeq_f32(w, edge);
    const uint32x4_t num =
        vsubq_u32(vdupq_n_u32(0), vaddq_u32(vaddq_u32(n1, n2), vaddq_u32(n3, n4)));
#define NEAR(A, N) vorrq_u32(vceqzq_f32(A), N)
    const uint32x4_t masked =
        vandq_u32(vandq_u32(NEAR(x, n1), NEAR(y, n2)), vandq_u32(NEAR(z, n3), NEAR(w, n4)));
#undef NEAR
    const uint32x4_t run =
        vandq_u32(vcgtzq_f32(peak), vandq_u32(masked, vcgeq_u32(num, vdupq_n_u32(3))));
    x = vminq_f32(x, z);
    y = vminq_f32(y, w);
    a = vmaxq_f32(a, z);
    b = vmaxq_f32(b, w);
    for (int q = 4; q < 8; q += 2) {
        float32x4_t c = vabsq_f32(cob_sme_peek(col + q * ldb, single));
        float32x4_t d = vabsq_f32(cob_sme_peek(col + (q + 1) * ldb, single));
        x = vminq_f32(x, c);
        a = vmaxq_f32(a, c);
        y = vminq_f32(y, d);
        b = vmaxq_f32(b, d);
    }
    const float32x4_t top8 = vmaxq_f32(a, b);
    const uint32x4_t narrow =
        vandq_u32(vcgtzq_f32(top8), vcgeq_f32(vminq_f32(x, y), vmulq_n_f32(top8, .9375f)));
    return vorrq_u32(vorrq_u32(run, narrow),
                     vorrq_u32(vandq_u32(vcgtzq_f32(a), vcgeq_f32(x, vmulq_n_f32(a, .9995f))),
                               vandq_u32(vcgtzq_f32(b), vcgeq_f32(y, vmulq_n_f32(b, .9995f)))));
}

static inline enum cob_sme_run cob_sme_column_groups(const float *b, size_t ldb, size_t n, size_t k,
                                                     size_t step)
{
    const size_t count = k >= COB_SIGN_MIN ? COB_SIGN_RUN : COB_SHORT_RUN;
    const float ratio = k >= COB_SIGN_DEPTH ? .4f : .95f;
    uint32x4_t repeat = vdupq_n_u32(0), signed_run = repeat;
    const int single = step == 1;
    for (size_t j = 0; j < n; j += step) {
        /* Overlap the last complete group. All reads stay in the row. */
        const float *col = b + (j + step <= n ? j : n - step);
        repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + ldb, ldb, single));
        repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + (k - 5) * ldb, ldb, single));

        /* Column form of the row filter. If x differs from both y
           and w but there are only two magnitudes, y must equal w. */
        uint32x4_t maybe = vdupq_n_u32(0);
        for (size_t p = COB_PROBE_START; p + 8 <= k; p += COB_PROBE_STEP) {
            const float *v = col + p * ldb;
#define ABS_AT(J) vreinterpretq_u32_f32(vabsq_f32(cob_sme_peek(v + (J) * ldb, single)))
            uint32x4_t x = ABS_AT(0), y = ABS_AT(1), z = ABS_AT(2), w = ABS_AT(3);
#undef ABS_AT
            uint32x4_t same = vorrq_u32(vceqq_u32(x, y), vceqq_u32(x, w));
            const uint32x4_t even = vabdq_u32(x, z), odd = vabdq_u32(y, w);
            const uint32x4_t close = vcltq_u32(vminq_u32(even, odd), vdupq_n_u32(16384));
            const uint32x4_t narrow = vcleq_u32(vmaxq_u32(even, odd), vdupq_n_u32(1u << 20));
            maybe = vorrq_u32(maybe, vorrq_u32(same, vorrq_u32(close, narrow)));
        }
        if (vmaxvq_u32(maybe)) {
            for (size_t p = COB_PROBE_START; p + 8 <= k; p += COB_PROBE_STEP)
                repeat = vorrq_u32(repeat,
                                   vorrq_u32(cob_sme_column_repeat(col + p * ldb, ldb, single),
                                             cob_sme_column_plateau(col + p * ldb, ldb, single)));
        }
        if (k >= 1024)
            repeat = vorrq_u32(repeat, cob_sme_column_repeat(col + (k / 2 - 2) * ldb, ldb, single));

        uint32x4_t changed = vdupq_n_u32(0), matches = changed;
        float32x4_t v0 = vabsq_f32(cob_sme_peek(col, single)),
                    v1 = vabsq_f32(cob_sme_peek(col + ldb, single)),
                    v2 = vabsq_f32(cob_sme_peek(col + 2 * ldb, single)),
                    v3 = vabsq_f32(cob_sme_peek(col + 3 * ldb, single));
        float32x4_t lo = vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)),
                    hi = vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)), start = hi;
        /* At short depths only two outcomes remain possible. A
           narrow range must hold on the first four values. Three
           recurrences of their maximum require at least one match
           in the first two of the remaining four positions. */
        if (k < COB_SIGN_MIN) {
            float32x4_t a0 = vabsq_f32(cob_sme_peek(col + 4 * ldb, single)),
                        b0 = vabsq_f32(cob_sme_peek(col + 5 * ldb, single));
            uint32x4_t first = vandq_u32(vcgtzq_f32(hi), vcgeq_f32(lo, vmulq_n_f32(hi, ratio)));
            uint32x4_t second = vorrq_u32(vceqq_f32(a0, hi), vceqq_f32(b0, hi));
            if (!vmaxvq_u32(vorrq_u32(first, second))) continue;
        }
        for (size_t p = 4; p < count; ++p) {
            float32x4_t v = cob_sme_peek(col + p * ldb, single);
            matches = vsubq_u32(matches, vceqq_f32(start, vabsq_f32(v)));
            if (k >= COB_SIGN_MIN) {
                /* The top bit records a sign change at a lag of four. */
                float32x4_t prev = cob_sme_peek(col + (p - 4) * ldb, single);
                changed = vorrq_u32(
                    changed, veorq_u32(vreinterpretq_u32_f32(v), vreinterpretq_u32_f32(prev)));
            }
            lo = vminq_f32(lo, vabsq_f32(v));
            hi = vmaxq_f32(hi, vabsq_f32(v));
        }
        const uint32x4_t active = vcgtzq_f32(hi);
        if (k >= COB_SIGN_MIN)
            signed_run = vorrq_u32(signed_run,
                                   vandq_u32(active, vcgezq_s32(vreinterpretq_s32_u32(changed))));
        const uint32x4_t frequent = vcgeq_u32(matches, vdupq_n_u32(COB_REPEAT_HITS));
        repeat = vorrq_u32(repeat, vandq_u32(vcgtzq_f32(start), frequent));
        repeat = vorrq_u32(repeat, vandq_u32(active, vcgeq_f32(lo, vmulq_n_f32(hi, ratio))));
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
        if (line[0] == 0.f || line[1] == 0.f) continue;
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
        if (vmaxvq_u32(vandq_u32(same, vcgtzq_f32(vminq_f32(x, y))))) return 1;
    }
    return 0;
}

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

/* Short sums can skip the pattern scan altogether. For the longer
   ones, trade off an extra pass over B against shorter dot products.
   Each limit includes the cost of combining partial results in C.
   See tools/apple-pairs/chains.py for the unit-input bounds. */
static inline int cob_sme_half_input(const float *b, size_t count, int columns)
{
    /* The next float above 1/2 lets both scans include the endpoint.
       With more columns the streaming scan can amortize its setup. */
    const float limit = 0x1.000002p-1f;
    if (vmaxvq_f32(vabsq_f32(vld1q_f32(b))) > .5f) return 0;
    return columns > 1 ? cob_sme_peak_below(b, 1, count, 0, limit)
                       : !cob_sme_over(b, count, limit);
}

#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
/* Allow a larger reduction when the actual row magnitudes keep
   the same error bound. Count mass in units of 2^-8 and roundoff in
   units of 2^-33. A positive mass strictly below 2^p has rounding
   error at most 2^(p-25). Use the next power even on exact ties. */
static inline unsigned cob_sme_row_cost(unsigned mass)
{
    return 1u << (32 - __builtin_clz(mass));
}

/* Assume unit-bounded operands and round-to-nearest as above. The
   mass of every prefix of A bounds the corresponding dot prefix,
   including any subset accumulated by an odd or even bank. */
static int cob_sme_certify_rows(int m, int k, const float *a, int lda, int depth)
{
    const unsigned limit = (1ULL << 33) / 500;
    for (int i = 0; i < m; ++i) {
        const float *row = a + (size_t)i * lda;
        unsigned budget = 0, prefix = 0;
        for (int p = 0; p < k; p += depth) {
            unsigned part = 0;
            const int end = p + depth < k ? p + depth : k;
#pragma clang loop unroll_count(6)
            for (int q = p; q < end; q += 16) {
                unsigned units = 16 * 256 + 2;
                if (q + 16 <= end) {
                    const float32x4x4_t v = vld1q_f32_x4(row + q);
                    const float32x4_t x = vaddq_f32(vabsq_f32(v.val[0]), vabsq_f32(v.val[1]));
                    const float32x4_t y = vaddq_f32(vabsq_f32(v.val[2]), vabsq_f32(v.val[3]));
                    const float mass = vaddvq_f32(vaddq_f32(x, y));
                    if (!(mass <= 16.f)) return 0;
                    /* Two extra units cover truncation, rounding the
                       16 magnitudes and all earlier dot roundoff. */
                    units = (unsigned)(mass * 256.f) + 2;
                }
                part += units;
                budget += 16 * cob_sme_row_cost(part);
            }
            if (m == 1) budget += cob_sme_row_cost(part);
            prefix += part;
            if (p) budget += cob_sme_row_cost(prefix);
            if (budget > limit) return 0;
        }
    }
    return depth;
}

/* Only for complete products after the pattern checks. For two
   rows, vector multiply-adds pay off from the second band of B.
   Three or four rows need at least three bands. Each limit includes
   the cost of combining the four banks and all slabs in chains.py. */
static int cob_sme_strip_depth(int m, int n, int k, const float *a, int lda)
{
    if (m < 2 || m > 4 || n <= (m == 2 ? 16 : 32) || n > 64 || k <= 408 || k > 3200) return 0;
    if (k > 1952) {
        /* Reject a large coefficient before paying for the full check.
           Only a scan of all active elements can qualify the product. */
        const float bound = 0x1.000002p-1f;
        if (cob_sme_over(a, 16, bound) || !cob_sme_peak_below(a, m, k, lda, bound)) return 0;
    }
    return k <= 832 ? 512 : k <= 1408 ? 256 : 128;
}

/* For wide products a short slab can cost less than the tests for
   correlated inputs. With |A|, |B| <= 1, each cap bounds the sum of
   all FMA and combination errors. See tools/apple-pairs/chains.py. */
static int cob_sme_row_depth(int m, int n, int k, const float *a, int lda)
{
    if (m > COB_SKINNY_GEMM_MAX_ROWS || n <= 64 || k < 512 || k > 2752 ||
        (m <= 4 && k <= 1536))
        return 0;
    if (k > 2048) {
        /* Only try the longer case if the first values are small.
           The bound still covers every row, including its final group. */
        if ((m >= 5 && n < 512) || vmaxvq_f32(vabsq_f32(vld1q_f32(a))) > .5f) return 0;
        return cob_sme_certify_rows(m, k, a, lda, k <= 2352 ? 96 : 64);
    }
    const int half = lda == k ? cob_sme_half_input(a, (size_t)m * k, k)
                              : cob_sme_peak_below(a, m, k, lda, 0x1.000002p-1f);
    if (half) {
        if (k <= 768) return 256;
        if (k <= 928) return 192;
        if (k <= 1408) return 128;
        if (k <= 1600) return 96;
        return 64;
    }
    if (k <= 512) return 192;
    if (k <= 752) return 128;
    if (k <= 848) return 96;
    if (k <= 1184) return 64;
    if (k > 1664) return 0;
    return cob_sme_certify_rows(m, k, a, lda, k <= 1360 ? 96 : 64);
}
#endif

static int cob_sme_narrow_depth(int m, int n, int k, const float *b, int ldb, int ldc)
{
    if (n < 2 || n > 4 || ldb != n || ldc != n) return 0;
    if (k <= 2048) return 2048;
    if (k <= 3072 && m <= 128) return 1024;
    if (k <= 3584 && m <= 32) return 512;
    /* At most sixteen rows fit in the FP64 scratch space. For very
       short slabs, only a few outputs repay the extra reductions. */
    if (k > 12544 || (m > 16 && k > 4096)) return 0;
    if (cob_sme_half_input(b, (size_t)k * n, n)) {
        if (k <= 4096) return 2048;
        if (k <= 6144) return 1024;
        return k <= 9728 ? 512 : 256;
    }
    if (m > 16) return 0;
    if (k <= 4608) return 512;
    if (k <= 6144) return 256;
    return k <= 7296 && (m <= 4 || n == 2) ? 128 : 0;
}

/* For a few long dots, widen the inputs and work directly in
   registers. Prefer the packed path when its longer slabs amortize
   the cost of the horizontal sums over at least three rows. */
static inline int cob_neon_deep_shape(int m, int n, int k, int ldb, int ldc, int depth)
{
    if (k <= 6144 || k > 65536 || n > 4 || m > 8 || ldb != n || ldc != n) return 0;
    if (n == 1) return cob_sme_dot_column(n) && m <= 4 && k > 8192;
    if (m > 4 && n != 2) return 0;
    return depth <= 128 || m <= 2;
}

/* The last four partial sums per row are combined in FP64. For a
   half-sized vector the 1024-term slabs can run to twice the depth.
   Return zero to use the usual input checks and long-dot safeguards. */
static int cob_sme_column_group(int n, int k, const float *b, int ldb, int ldc)
{
    if (!cob_sme_dot_column(n) || ldb != 1 || ldc != 1 || k < 4096 || k > 8192) return 0;
    if (k == 4096 || cob_sme_half_input(b, k, 1)) return 1024;
    if (k <= 5632) return 512;
    return k <= 7936 ? 256 : 0;
}

#include "cob_sme_signs.inc"
#include "cob_sme_ratios.inc"

static int cob_sme_flat_rows(size_t m, const float *a, size_t lda)
{
    for (size_t i = 0; i < m; ++i) {
        const float32x4_t v = vabsq_f32(vld1q_f32(a + i * lda));
        const float lo = vminvq_f32(v);
        if (lo > 0.f && lo >= .999f * vmaxvq_f32(v)) return 1;
    }
    return 0;
}

/* A flat factor can make products with quite different magnitudes
   round the same way. Check both orientations, including the side
   skipped by the run probes. Ignore zero padding. */
static int cob_sme_flat_factor(size_t m, size_t n, size_t k, const float *a, size_t lda,
                               const float *b, size_t ldb)
{
    const size_t p = k / 2;
    const size_t step = n < 4 ? 1 : 4;
    uint32x4_t hit = vdupq_n_u32(0);
    for (size_t j = 0; j < n; j += step) {
        const float *col = b + p * ldb + (j + step <= n ? j : n - step);
        const float32x4_t x = vabsq_f32(cob_sme_peek(col, step == 1));
        const float32x4_t y = vabsq_f32(cob_sme_peek(col + ldb, step == 1));
        const float32x4_t z = vabsq_f32(cob_sme_peek(col + 2 * ldb, step == 1));
        const float32x4_t w = vabsq_f32(cob_sme_peek(col + 3 * ldb, step == 1));
        const float32x4_t lo = vminq_f32(vminq_f32(x, y), vminq_f32(z, w));
        const float32x4_t hi = vmaxq_f32(vmaxq_f32(x, y), vmaxq_f32(z, w));
        hit = vorrq_u32(hit, vandq_u32(vcgtzq_f32(lo), vcgeq_f32(lo, vmulq_n_f32(hi, .999f))));
    }
    return vmaxvq_u32(hit) || cob_sme_flat_rows(m, a + p, lda);
}

/* A gap can also hide every sample in the second half of a dot.
   Check the first quarter independently of those samples on short
   reductions. On ordinary inputs a small term in each line usually
   rules out a sustained run at this scale. */
static inline int cob_sme_quarter_candidate(size_t m, size_t n, size_t k, const float *a,
                                            size_t lda, const float *b, size_t ldb)
{
    const size_t p = k / 4;
    const float cutoff = k <= 512 ? .25f : .15625f;
    if (m <= 4 || n > 2 * m) return cob_sme_row_mass(a + p, lda, m, 32, cutoff, 32);
    return cob_sme_column_mass(b + p * ldb, ldb, n, 32, cutoff, 32);
}

static inline int cob_sme_quarter_pair(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                       const float *b, size_t ldb)
{
    const size_t p = k / 4;
    return cob_ratio_probe(m, n, a + p, lda, b + p * ldb, ldb);
}

static int cob_sme_risky_pairs(int m, int n, int k, const float *a, int lda, const float *b,
                               int ldb, enum cob_dot_pattern result)
{
    /* The central sign window and the later magnitude probes are
       independent. Interruptions can hide a signal in either one. */
    if ((k >= COB_WINDOW_MIN || (k >= 512 && m >= 5 && n >= 16 && result == COB_DOTS_MIXED)) &&
        cob_sign_pairs(m, n, k, a, lda, b, ldb))
        return 1;
    if (k < COB_SME_DOT_SCAN) return 0;
    if (k < COB_SIGN_DEPTH && cob_sme_flat_factor(m, n, k, a, lda, b, ldb)) return 1;
    if (n <= 1) return 0;
    const int candidate = k >= 512 && cob_sme_pair_candidate(m, n, k, a, lda, b, ldb);
    if (candidate && cob_ratio_pairs(m, n, k, a, lda, b, ldb)) return 1;
    if (k > 1536) return 0;
    if (!candidate && (k > COB_SIGN_MIN || !cob_sme_quarter_candidate(m, n, k, a, lda, b, ldb)))
        return 0;
    return cob_sme_quarter_pair(m, n, k, a, lda, b, ldb);
}

/* Four equal magnitudes can be the start of a constant run with
   cancelling outliers later in the dot. Leave the regular pattern
   checks in place for that case, even if the run starts small. */
static inline int cob_sme_small_prefix(const float *row)
{
    const float32x4_t first = vabsq_f32(vld1q_f32(row));
    const float peak = vmaxvq_f32(first);
    return peak <= .5f && peak != vminvq_f32(first);
}

/* Check the cheaper side first. A sign run by itself only needs shorter
   reductions. Low variation in either operand calls for wider sums if
   the other side is also suspect or the sampled dots are correlated. */
static enum cob_dot_pattern cob_sme_input_pattern(int m, int n, int k, const float *a, int lda,
                                                  const float *b, int ldb, int defer)
{
    /* Under the unit-input assumption a prefix of half-sized terms
       delays the first high-error additions in a linear FMA chain.
       Check every row of A or every column of B before skipping the scan. */
    if (k >= COB_SME_DOT_SCAN && k <= 408) {
        /* See tools/apple-pairs/chains.py for the rounding bound at
           every step. The comparison is strict against nextafter(.5, 1). */
        const float bound = 0x1.000002p-1f;
        const size_t length =
            k < 354 ? 16 * (1 + (k - COB_SME_DOT_SCAN) / 7) : 128 + 16 * ((k - 354) / 6);
        if ((size_t)n > 2 * (size_t)m || (m >= 32 && n > m && k >= 358)) {
            if (cob_sme_small_prefix(a)) {
                if (m >= 32 && k >= 358) {
                    if (cob_sme_peak_below(a, m, length, lda, bound)) return COB_DOTS_MIXED;
                } else {
                    int i = 0;
                    for (; i < m; ++i)
                        if (cob_sme_over(a + (size_t)i * lda, length, bound)) break;
                    if (i == m) return COB_DOTS_MIXED;
                }
            }
        } else if (m >= 64 && n >= 64 && ldb == n && cob_sme_small_prefix(b) &&
                   cob_sme_peak_below(b, 1, length * n, 0, bound)) {
            return COB_DOTS_MIXED;
        }
    }
    enum cob_dot_pattern result = cob_sme_sample_pattern(m, n, k, a, lda, b, ldb);
    if (result == COB_DOTS_PARALLEL || result == COB_DOTS_SPARSE) return result;
    const int left = (m <= 2 && n > 1) || (size_t)n > 2 * (size_t)m;
    enum cob_sme_run x = left ? cob_sme_row_run(a, lda, m, k) : cob_sme_column_run(b, ldb, n, k);
    /* With no run and an ordinary sample the pair checks are the
       only remaining reason to request a wider sum. */
    if (defer && !x && result == COB_DOTS_MIXED) return COB_DOTS_PENDING;
    if (cob_sme_risky_pairs(m, n, k, a, lda, b, ldb, result)) return COB_DOTS_PARALLEL;
    if (!x && result == COB_DOTS_MIXED) return result;
    if (x == COB_RUN_LOW_VARIATION && result == COB_DOTS_COHERENT) return COB_DOTS_PARALLEL;
    enum cob_sme_run y = left ? cob_sme_column_run(b, ldb, n, k) : cob_sme_row_run(a, lda, m, k);
    if (!y && result == COB_DOTS_MIXED) return result;
    if (x == COB_RUN_LOW_VARIATION || y == COB_RUN_LOW_VARIATION) {
        if (result == COB_DOTS_MIXED && m >= 128 && n >= 128 && k >= 1024 && m <= 65536 &&
            n <= 65536 && k <= 65536)
            return COB_DOTS_LINES;
        return COB_DOTS_PARALLEL;
    }
    /* A sign run or a correlated sample can survive both the scale
       filter and the probes in the second half. A 512-term slab may
       still round repeatedly in the same direction. */
    if (k > COB_SIGN_MIN && cob_sme_quarter_pair(m, n, k, a, lda, b, ldb)) return COB_DOTS_PARALLEL;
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
        return cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
    } else if (k <= 8192 && m > 16 && n > 1) {
        if (k <= 512) return 0;
        return cob_sgemm_sme_classical(m, n, k, a, lda, b, ldb, c, ldc, 512) ||
               cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
    }

    /* Keep short products inside one streaming region. Reuse the
       packed operands and reduce the group length at greater depths. */
    if (m >= 16 && n >= 64 && k > 8192 && k <= 65536) {
        const int slab = k <= 24576 ? 256 : (k <= 32768 ? 192 : 64);
        if (cob_sgemm_sme_wide(m, n, k, a, lda, b, ldb, c, ldc, slab)) return 1;
    }

    const int mc = cob_min_i32(m, 512), nc = cob_min_i32(n, 1024);
    /* The one-column kernel already reduces multiple independent sums. */
    int kc = 512;
    if (cob_sme_dot_column(n))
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
    if (n == ldc) {
        const size_t count = (size_t)m * n;
        if (count >= 1024 ? cob_sme_peak_below(c, 1, count, 0, bound)
                          : !cob_sme_over(c, count, bound))
            return;
    }
    for (size_t i = 0; i < (size_t)m; i += 128) {
        const int rows = cob_min_i32(128, m - (int)i);
        for (size_t j = 0; j < (size_t)n; j += 256) {
            const int cols = cob_min_i32(256, n - (int)j);
            cob_sme_repair_tile(rows, cols, k, a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc,
                                bound);
        }
    }
}

/* A short sample can suggest an exact integer representation. Validate
   every value while packing before doing *any* arithmetic on the output. */
typedef struct {
    int group;
    float left, right;
} cob_sme_fixed_format;

static float cob_sme_fixed_step(const float *matrix, size_t rows, size_t stride, int *group)
{
    /* The low set bit of the combined 16.16 fixed-point magnitudes
       suggests a power of two. Truncation or saturation here can
       cost a packing attempt but cannot admit a lossy conversion. */
    uint32x4_t common = vdupq_n_u32(0);
    float32x4_t lo = vdupq_n_f32(0.f), hi = lo;
    for (size_t t = 0; t < 8; ++t) {
        const float *row = matrix + ((rows - 1) * t / 7) * stride;
        for (size_t j = 0; j < 128; j += 4) {
            float32x4_t x = vld1q_f32(row + j);
            lo = vminq_f32(lo, x);
            hi = vmaxq_f32(hi, x);
            common = vorrq_u32(common, vcvtq_n_u32_f32(vabsq_f32(x), 16));
        }
    }
    const uint32x2_t each = vorr_u32(vget_low_u32(common), vget_high_u32(common));
    const uint32_t bits = vget_lane_u32(each, 0) | vget_lane_u32(each, 1);
    float step = bits ? (float)(bits & (0u - bits)) * 0x1p-16f : 1.f;
    const float lower = vminvq_f32(lo), upper = vmaxvq_f32(hi);
    if (lower < -128.f * step || upper > 128.f * step) return 0.f;
    /* If the sampled rows contain only even multiples, finer steps
       can still fit in a byte. Use the spare bits for unobserved rows. */
    while (bits && step > 0x1p-16f && lower >= -64.f * step && upper <= 63.5f * step) step *= .5f;
    if (upper > 127.f * step) *group = 2;
    return step;
}

/* A nonzero low fraction bit in either prefix already rules out
   the integer path. Both operands must have at least four entries. */
static inline int cob_sme_fixed_prefix(const float *a, const float *b)
{
    uint32x4_t bits =
        vorrq_u32(vreinterpretq_u32_f32(vld1q_f32(a)), vreinterpretq_u32_f32(vld1q_f32(b)));
    return vmaxvq_u32(vshlq_n_u32(bits, 16)) == 0;
}

static int cob_sme_fixed_candidate(int m, int n, int k, const float *a, int lda, const float *b,
                                   int ldb, enum cob_dot_pattern pattern, cob_sme_fixed_format *out)
{
    if (m < 128 || n < 128 || k < 128 || k > 65536) return 0;
    const int widen =
        pattern == COB_DOTS_PARALLEL || pattern == COB_DOTS_SPARSE || pattern == COB_DOTS_LINES;
    /* Full verification and packing need enough work to pay for
       themselves. For ordinary products only try the four-way
       path, when the harmonic mean of M and N reaches 768. */
    if (!widen && (size_t)m * n < 384 * ((size_t)m + n)) return 0;
    /* Any value with more than eight significant bits rules out this
       path. Make the ordinary full-precision case cheap to recognize. */
    if (!cob_sme_fixed_prefix(a, b)) return 0;
    out->group = 4;
    out->left = cob_sme_fixed_step(a, m, lda, &out->group);
    if (out->left == 0.f) return 0;
    out->right = cob_sme_fixed_step(b, k, ldb, &out->group);
    if (out->right == 0.f || (!widen && out->group == 2)) return 0;
    if (out->group == 2 && k > 32768 && (size_t)m * n < 192 * ((size_t)m + n)) return 0;
    const char *feature =
        out->group == 4 ? "hw.optional.arm.SME_I8I32" : "hw.optional.arm.SME_I16I32";
    int present = 0;
    size_t size = sizeof(present);
    return !sysctlbyname(feature, &present, &size, NULL, 0) && present;
}

extern int cob_sme_gram(size_t m, size_t k, const float *a, size_t lda, const float *b, size_t ldb,
                        float *c, size_t ldc, double *sums);

/* A sampled diagonal match can be a Gram product. Compare the entire
   transpose before using symmetry. Biased and nearly constant rows
   need wide products even away from the diagonal. */
static int cob_sme_maybe_gram(int m, int n, int k, const float *a, int lda, const float *b, int ldb)
{
    return m == n && m >= 128 && k >= COB_SME_DOT_SCAN && k <= 65536 && a[0] == b[0] &&
           a[lda] == b[1] && a[2] == b[(size_t)2 * ldb] &&
           a[(size_t)(m - 1) * lda + k - 1] == b[(size_t)(k - 1) * ldb + m - 1];
}

static int cob_sme_gram_product(int rows, int k, const float *a, int lda, const float *b, int ldb,
                                float *c, int ldc)
{
    const size_t count = rows;
    const int half = rows / 2;
    /* The symmetry shortcut must not undo the decision to widen
       a flat or reciprocal pair. Once B is verified as the transpose
       of A, every flat column is already covered by the row check. */
    if (cob_sme_row_run(a, lda, count, k) != COB_RUN_NONE ||
        (k < COB_SIGN_DEPTH && cob_sme_flat_rows(count, a + k / 2, lda)) ||
        cob_sme_quarter_pair(count, count, k, a, lda, b, ldb) ||
        (k >= 1024 && cob_sme_cycle(count, 0, a, lda, b, ldb)) ||
        (k >= COB_WINDOW_MIN && cob_sign_gram(count, k, a, lda)) ||
        cob_sme_sample_pattern(half, half, k, a, lda, b + (rows - half), ldb) != COB_DOTS_MIXED) {
        int f64 = 0;
        size_t size = sizeof(f64);
        if (count < 256 || sysctlbyname("hw.optional.arm.FEAT_SME_F64F64", &f64, &size, NULL, 0) ||
            !f64)
            return 0;
        return cob_sme_gram(count, k, a, lda, b, ldb, c, ldc, NULL);
    }
    /* Avoid a large side allocation if the packed operand cannot fit. */
    if (count * k > (128u * 1024 * 1024) / sizeof(float)) return 0;
    const size_t padded = (count + 15) / 16 * 16;
    double *sums = aligned_alloc(128, padded * sizeof(*sums));
    if (!sums) return 0;
    const int ok = cob_sme_gram(count, k, a, lda, b, ldb, c, ldc, sums);
    if (ok) {
        /* Each 16-row block keeps even and odd norms in separate vectors. */
        for (size_t i = 0; i < count; ++i)
            c[i * ldc + i] = (float)sums[(i / 16) * 16 + (i % 16) / 2 + (i % 2) * 8];
    }
    free(sums);
    return ok;
}

/* A short run of equal or nearly equal values can occur by chance,
   especially when a large input has only a few thousand possible
   magnitudes. If the dot and sign checks passed, save the individual
   rows and columns which raised the run flag. Recompute all their
   outputs with wide arithmetic. Dense flags keep the full wide path. */
enum { COB_SME_SUSPECTS = 256 };
typedef struct {
    int nr, nc;
    int rows[COB_SME_SUSPECTS];
    int cols[COB_SME_SUSPECTS];
} cob_sme_suspects;

/* A second, unflagged reduction can have a zero prefix followed by
   a periodic or consistently signed stretch. Check inside the row
   or column as well. At K >= 1024 the last 3/4 contains a complete
   sign probe and the 512-term search for a repeated pair. */
static int cob_sme_suspect_row(const float *a, int lda, int k)
{
    const float *mid = a + k / 4;
    return cob_sme_row_run(a, lda, 1, k) != COB_RUN_NONE ||
           cob_sme_row_run(mid, lda, 1, COB_SIGN_MIN) != COB_RUN_NONE ||
           cob_sme_cycle(1, 0, mid, lda, NULL, 0);
}

static int cob_sme_suspect_cols(const float *b, int ldb, int width, int k)
{
    const float *mid = b + (size_t)(k / 4) * ldb;
    return cob_sme_column_run(b, ldb, width, k) != COB_RUN_NONE ||
           cob_sme_column_run(mid, ldb, width, COB_SIGN_MIN) != COB_RUN_NONE ||
           cob_sme_cycle(0, width, NULL, 0, mid, ldb);
}

static int cob_sme_find_lines(cob_sme_suspects *lines, int m, int n, int k, const float *a, int lda,
                              const float *b, int ldb)
{
    lines->nr = lines->nc = 0;
    for (int i = 0; i < m; i++) {
        if (cob_sme_suspect_row(a + (size_t)i * lda, lda, k)) {
            if (lines->nr >= COB_SME_SUSPECTS || lines->nr >= m / 32) return 0;
            lines->rows[lines->nr++] = i;
        }
    }
    for (int j = 0; j < n; j += 4) {
        int w = cob_min_i32(4, n - j);
        if (!cob_sme_suspect_cols(b + j, ldb, w, k)) continue;
        for (int p = j; p < j + w; ++p) {
            if (cob_sme_suspect_cols(b + p, ldb, 1, k)) {
                if (lines->nc >= COB_SME_SUSPECTS || lines->nc >= n / 32) return 0;
                lines->cols[lines->nc++] = p;
            }
        }
    }
    return lines->nr && lines->nc;
}

static int cob_sme_treat_lines(int m, int n, int k, const float *a, int lda, const float *b,
                               int ldb, float *c, int ldc)
{
    cob_sme_suspects lines;
    if (!cob_sme_find_lines(&lines, m, n, k, a, lda, b, ldb)) return 0;
    const size_t nr = lines.nr, nc = lines.nc;
    /* Limit each gather to a total of 32 MiB for input and output,
       even at the largest eligible dimensions. */
    const size_t cap = (32u * 1024 * 1024) / sizeof(float);
    const size_t space_a = nr * ((size_t)k + n), space_b = nc * ((size_t)k + m);
    const size_t space = space_a > space_b ? space_a : space_b;
    const size_t bytes = (space > cap ? cap : space) * sizeof(float);
    float *work = cob_aligned_alloc(128, bytes);
    if (!work) return 0;

    /* Strassen's sums can propagate the exceptional inputs to a
       different quadrant, outside the rows and columns repaired below. */
    if (!cob_sgemm_sme_classical(m, n, k, a, lda, b, ldb, c, ldc, 1024)) {
        free(work);
        return 0;
    }
    cob_sme_check_large(m, n, k, a, lda, b, ldb, c, ldc);

    /* Compact the affected lines into two small products, sharing
       the original unflagged operand and a temporary result. */
    const size_t max_rows = cap / ((size_t)k + n);
    for (size_t row = 0; row < nr; row += max_rows) {
        const size_t h = nr - row < max_rows ? nr - row : max_rows;
        float *tmp = work + h * k;
        for (size_t t = 0; t < h; ++t)
            memcpy(work + t * k, a + (size_t)lines.rows[row + t] * lda, k * sizeof(float));
        cob_sme_coherent_product((int)h, n, k, work, k, b, ldb, tmp, n, COB_DOTS_PARALLEL);
        for (size_t t = 0; t < h; ++t)
            memcpy(c + (size_t)lines.rows[row + t] * ldc, tmp + t * n, n * sizeof(float));
    }

    const size_t max_cols = cap / ((size_t)k + m);
    for (size_t col = 0; col < nc; col += max_cols) {
        const size_t w = nc - col < max_cols ? nc - col : max_cols;
        float *tmp = work + w * k;
        for (int p = 0; p < k; ++p)
            for (size_t t = 0; t < w; ++t)
                work[p * w + t] = b[(size_t)p * ldb + lines.cols[col + t]];
        cob_sme_coherent_product(m, (int)w, k, a, lda, work, (int)w, tmp, (int)w,
                                 COB_DOTS_PARALLEL);
        for (int i = 0; i < m; ++i)
            for (size_t t = 0; t < w; ++t)
                c[(size_t)i * ldc + lines.cols[col + t]] = tmp[i * w + t];
    }
    free(work);
    return 1;
}
