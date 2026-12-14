/* A row and column can have very different magnitudes while their
   products all round to nearly the same number. In that case the
   magnitude ratios at adjacent positions are approximately reciprocal.

   This is a risk estimate for the same unit-scale inputs as the sign
   check. A missed pattern leaves the ordinary FP32 reduction in place.
   Neither a shared bucket nor an equal key is enough to change it. */
static inline unsigned cob_ratio_key(float x, float y)
{
    x = __builtin_fabsf(x);
    y = __builtin_fabsf(y);
    if (!(x >= 0x1p-7f && y >= 0x1p-7f && x <= 2.f && y <= 2.f)) return 0;
    const float ratio = x / y;
    uint32_t bits;
    memcpy(&bits, &ratio, sizeof(bits));
    /* Keep 13 fraction bits and three low exponent bits. Reserve zero
       for an unusable pair, including a zero denominator. */
    const unsigned key = (bits >> 10) & 65535;
    return key ? key : 1;
}

static __attribute__((noinline)) int cob_ratio_confirm(const float *row, const float *col,
                                                       size_t ldb, size_t p)
{
    const float target = __builtin_fabsf(row[p] * col[p * ldb]);
    if (target < 0x1p-7f) return 0;
    const float tolerance = target * .000125f;
    const float other = __builtin_fabsf(row[p + 1] * col[(p + 1) * ldb]);
    if (!(__builtin_fabsf(other - target) <= tolerance)) return 0;
    /* Look on both sides of the probe. An interruption may start
       immediately after the matching terms. */
    row -= 12;
    col -= 12 * ldb;
    int hits = 0;
    for (size_t t = 0; t < 24; ++t) {
        const float prod = __builtin_fabsf(row[t] * col[t * ldb]);
        hits += __builtin_fabsf(prod - target) <= tolerance;
    }
    return hits >= 12;
}

static __attribute__((noinline)) int cob_ratio_probe(size_t m, size_t n, const float *a, size_t lda,
                                                     const float *b, size_t ldb)
{
    /* Three disjoint pairs leave two chances when one is interrupted.
       A link stores a one-based slot in the high half and a key in
       the low half. Limit the entire index to 20 KiB per caller. */
    enum { bins = 2048, lines = 1024, pairs = 3 };
    uint32_t head[bins], previous[pairs * lines];
    for (size_t begin = 0; begin < m; begin += lines) {
        const size_t rows = m - begin < lines ? m - begin : lines;
        memset(head, 0, sizeof(head));
        for (size_t i = 0; i < rows; ++i) {
            const float *row = a + (begin + i) * lda;
            for (unsigned j = 0; j < pairs; ++j) {
                unsigned key = cob_ratio_key(row[2 * j], row[2 * j + 1]);
                if (!key) continue;
                unsigned id = (key ^ (key >> 11) ^ (j << 9)) & (bins - 1);
                unsigned slot = pairs * i + j;
                previous[slot] = head[id];
                head[id] = ((slot + 1) << 16) | key;
            }
        }
        for (size_t t = 0; t < n; ++t) {
            const float *col = b + t;
            for (unsigned j = 0; j < pairs; ++j) {
                unsigned key = cob_ratio_key(col[(2 * j + 1) * ldb], col[2 * j * ldb]);
                if (!key) continue;
                unsigned id = (key ^ (key >> 11) ^ (j << 9)) & (bins - 1);
                unsigned checks = 0;
                for (uint32_t h = head[id]; h; h = previous[(h >> 16) - 1]) {
                    unsigned slot = (h >> 16) - 1;
                    if ((h & 65535) != key || slot % pairs != j) continue;
                    const float *row = a + (begin + slot / pairs) * lda;
                    if (cob_ratio_confirm(row, col, ldb, 2 * j)) return 1;
                    /* Repeated rows can share a key by construction. */
                    if (++checks == 4) break;
                }
            }
        }
    }
    return 0;
}

static inline int cob_ratio_pairs(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                  const float *b, size_t ldb)
{
    const size_t first = k / 2, second = 3 * k / 4;
    if (cob_ratio_probe(m, n, a + first, lda, b + first * ldb, ldb) ||
        cob_ratio_probe(m, n, a + second, lda, b + second * ldb, ldb))
        return 1;
    /* A gap can cover both probes. On short reductions a cheap
       magnitude check has already selected a small set of candidates. */
    const size_t center = 3 * k / 8;
    return k <= 1536 && cob_ratio_probe(m, n, a + center, lda, b + center * ldb, ldb);
}

extern int cob_sme_column_mass(const float *b, size_t ldb, size_t n, size_t width, float cutoff,
                               unsigned required);

static inline int cob_sme_row_mass(const float *a, size_t lda, size_t m, size_t width, float cutoff,
                                   unsigned required)
{
    for (size_t i = 0; i < m; ++i) {
        const float *row = a + i * lda;
        uint32x4_t matches = vdupq_n_u32(0);
#pragma clang loop unroll_count(8)
        for (size_t p = 0; p < width; p += 4) {
            const float32x4_t x = vabsq_f32(vld1q_f32(row + p));
            matches = vsubq_u32(matches, vcgeq_f32(x, vdupq_n_f32(cutoff)));
        }
        if (vaddvq_u32(matches) >= required) return 1;
    }
    return 0;
}

static inline float cob_sme_first_peak(const float *v)
{
    const float32x4x4_t y = vld1q_f32_x4(v);
    float32x4_t x = vmaxq_f32(vabsq_f32(y.val[0]), vabsq_f32(y.val[1]));
    float32x4_t z = vmaxq_f32(vabsq_f32(y.val[2]), vabsq_f32(y.val[3]));
    return vmaxvq_f32(vmaxq_f32(x, z));
}

/* Indexing every line is expensive on shorter reductions. Estimate
   the scale near the start of the input and count sustained large
   terms on the cheaper side. At low scale a few interruptions can
   account for almost all the small terms. Widen the window when even
   ordinary data has many large terms. Bypass this filter for long
   reductions or when the operands have very different scales. */
static inline int cob_sme_pair_candidate(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                         const float *b, size_t ldb)
{
    if (k > 1536) return 1;
    const int rows = n > 2 * m || m <= 4;
    const float left = cob_sme_first_peak(a);
    const float right = n >= 16 ? cob_sme_first_peak(b) : left;
    if (left * 1.6f < right || right * 1.6f < left) return 1;

    const float peak = rows ? left : right;
    const float cutoff = k <= 768 ? .5f : k <= 1024 ? .3125f : .15625f;
    const size_t first = k / 2;
    const size_t second = 3 * k / 4;
    /* On compact B, catch even a single large term near either
       position if the first values all fall below the shortest cutoff. */
    if (!rows && k <= 768 && peak < cutoff && ldb == n && n >= 64)
        return !cob_sme_peak_below(b + first * ldb, 2, 16 * n, (second - first) * ldb, cutoff);

    /* Each additional multiple of the cutoff adds 32 positions.
       The maximum widths of 64, 128 and 224 for unit-scale inputs
       fit after 3K/4. Use the full check for larger peaks. */
    if (peak > 1.f) return 1;
    const unsigned groups = 1 + (peak > cutoff) + (peak > 2 * cutoff) + (peak > 3 * cutoff) +
                            (peak > 4 * cutoff) + (peak > 5 * cutoff) + (peak > 6 * cutoff);
    const unsigned width = 32 * groups;
    const unsigned required = width - (groups == 1 ? 20 : groups == 2 ? 16 : 15);
    if (rows)
        return cob_sme_row_mass(a + first, lda, m, width, cutoff, required) ||
               cob_sme_row_mass(a + second, lda, m, width, cutoff, required);
    return cob_sme_column_mass(b + first * ldb, ldb, n, width, cutoff, required) ||
           cob_sme_column_mass(b + second * ldb, ldb, n, width, cutoff, required);
}
