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

/* Evaluate four independent pairs at once. Set the unused inputs
   to 0/1 before dividing so even a zero denominator is harmless. */
static inline uint16x4_t cob_ratio_keys(float32x4_t x, float32x4_t y)
{
    x = vabsq_f32(x);
    y = vabsq_f32(y);
    uint32x4_t valid = vandq_u32(vcgeq_f32(vminq_f32(x, y), vdupq_n_f32(0x1p-7f)),
                                 vcleq_f32(vmaxq_f32(x, y), vdupq_n_f32(2.f)));
    x = vbslq_f32(valid, x, vdupq_n_f32(0.f));
    y = vbslq_f32(valid, y, vdupq_n_f32(1.f));
    uint32x4_t bits = vreinterpretq_u32_f32(vdivq_f32(x, y));
    uint16x4_t key = vshrn_n_u32(bits, 10);
    return vand_u16(vmovn_u32(valid), vmax_u16(key, vdup_n_u16(1)));
}

/* Save three adjacent keys per column so the next 1024 rows can
   reuse them. Overlap the last four columns on an uneven edge. */
static inline void cob_ratio_columns(const float *b, size_t ldb, size_t n, uint16_t *keys)
{
    for (size_t t = 0; t < n; t += 4) {
        const size_t j = t + 4 <= n ? t : n - 4;
        uint16x4x3_t v;
#pragma clang loop unroll(full)
        for (size_t q = 0; q < 3; ++q)
            v.val[q] = cob_ratio_keys(vld1q_f32(b + (2 * q + 1) * ldb + j),
                                      vld1q_f32(b + 2 * q * ldb + j));
        vst3_u16(keys + j * 3, v);
    }
}

static __attribute__((noinline)) int cob_ratio_index(size_t m, size_t n, const float *a, size_t lda,
                                                     const float *b, size_t ldb)
{
    /* Three disjoint pairs leave two chances when one is interrupted.
       Use 14 KiB of stack. A larger table shortens the chains on dense
       products. Both optimizations are optional and share at most
       256 KiB of heap space. */
    enum { lines = 1024, pairs = 3, small = 4096, large = 32768 };
    uint16_t local[small], previous[pairs * lines];
    const size_t extra = m > 256 && n >= 128 ? large : 0;
    const size_t count = extra + (n >= 256 && n <= 32768 ? pairs * n : 0);
    uint16_t *space = count ? malloc(count * sizeof(*space)) : NULL;
    const size_t bins = space && extra ? large : small;
    uint16_t *head = space && extra ? space : local;
    uint16_t *columns = space && count > extra ? space + extra : NULL;
    if (columns) cob_ratio_columns(b, ldb, n, columns);

    for (size_t begin = 0; begin < m; begin += lines) {
        const size_t rows = m - begin < lines ? m - begin : lines;
        memset(head, 0, bins * sizeof(*head));
        for (size_t i = 0; i < rows; ++i) {
            const float *row = a + (begin + i) * lda;
            if (i + 8 < rows) __builtin_prefetch(row + 8 * lda);
            const float32x4x2_t xy = vld2q_f32(row);
            const uint16x4_t keys = cob_ratio_keys(xy.val[0], xy.val[1]);
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < pairs; ++j) {
                unsigned key = keys[j];
                if (!key) continue;
                /* The bucket fixes the low 12 bits for a given pair.
                   Each link stores the pair number (1..3), a ten-bit
                   row offset and the high four key bits. Zero ends a list. */
                unsigned id = (key ^ (j << 10)) & (bins - 1);
                unsigned tag = ((j + 1) << 14) | (key >> 12);
                previous[j * lines + i] = head[id];
                head[id] = tag | (i << 4);
            }
        }
        for (size_t t = 0; t < n; ++t) {
            const float *col = b + t;
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < pairs; ++j) {
                unsigned key = columns ? columns[t * pairs + j]
                                       : cob_ratio_key(col[(2 * j + 1) * ldb], col[2 * j * ldb]);
                if (!key) continue;
                unsigned id = (key ^ (j << 10)) & (bins - 1);
                unsigned tag = ((j + 1) << 14) | (key >> 12);
                unsigned checks = 0;
                for (uint16_t h = head[id]; h; h = previous[(h >> 4) - lines]) {
                    if ((h & 0xc00fu) != tag) continue;
                    size_t i = (h >> 4) & (lines - 1);
                    const float *row = a + (begin + i) * lda;
                    if (cob_ratio_confirm(row, col, ldb, 2 * j)) {
                        free(space);
                        return 1;
                    }
                    /* Repeated rows can share a key by construction. */
                    if (++checks == 4) break;
                }
            }
        }
    }
    free(space);
    return 0;
}

/* With up to four rows the index would check every matching key.
   Test the necessary product gap in four columns at once, then apply
   the same key and window checks to any surviving group. */
static inline int cob_ratio_few(size_t rows, size_t n, const float *a, size_t lda, const float *b,
                                size_t ldb)
{
    for (size_t p = 0; p < 6; p += 2) {
        for (size_t t = 0; t < n; t += 4) {
            const size_t j = t + 4 <= n ? t : n - 4;
            const float32x4_t x = vld1q_f32(b + p * ldb + j), y = vld1q_f32(b + (p + 1) * ldb + j);
            uint32x4_t any = vdupq_n_u32(0);
            for (size_t i = 0; i < rows; i++) {
                const float *row = a + i * lda;
                const float32x4_t q = vabsq_f32(vmulq_n_f32(x, row[p]));
                const float32x4_t r = vabsq_f32(vmulq_n_f32(y, row[p + 1]));
                const float32x4_t tolerance = vmulq_n_f32(q, .000125f);
                const uint32x4_t close = vcleq_f32(vabdq_f32(q, r), tolerance);
                any = vorrq_u32(any, vandq_u32(close, vcgeq_f32(q, vdupq_n_f32(0x1p-7f))));
            }
            if (!vmaxvq_u32(any)) continue;
            for (size_t c = 0; c < 4; c++) {
                const float *col = b + j + c;
                unsigned key = cob_ratio_key(col[(p + 1) * ldb], col[p * ldb]);
                if (!key) continue;
                for (size_t i = 0; i < rows; i++) {
                    const float *row = a + i * lda;
                    if (cob_ratio_key(row[p], row[p + 1]) == key &&
                        cob_ratio_confirm(row, col, ldb, p))
                        return 1;
                }
            }
        }
    }
    return 0;
}

static inline int cob_ratio_probe(size_t m, size_t n, const float *a, size_t lda, const float *b,
                                  size_t ldb)
{
    if (n < 4 || m > 4) return cob_ratio_index(m, n, a, lda, b, ldb);
    return cob_ratio_few(m, n, a, lda, b, ldb);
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
