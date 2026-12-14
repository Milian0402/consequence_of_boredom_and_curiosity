/* Two random-looking vectors can multiply to a long run of the
   same value, then reverse sign and cancel. Look for such pairs away
   from the sampled rows and columns. This is a risk estimate. Missing
   a match leaves the usual FP32 reduction in place.

   Split 48 signs into four interleaved bands. Index rows by each band,
   identifying a pattern with its complement. Hash collisions only
   bring a pair forward for further tests. Confirm in a longer window
   before sending a mixed product to the wide sum. */
enum {
    COB_SIGN_BITS = 12,
    COB_SIGN_BANDS = 4,
    COB_SIGN_GROUPS = 1 << (COB_SIGN_BITS - 1),
    COB_SIGN_CHUNK = 16384,
    COB_SIGN_COLS = 1024,
    COB_SIGN_SAMPLES = COB_SIGN_BITS * COB_SIGN_BANDS
};

typedef struct {
    uint64_t bits;
    uint16_t chain[COB_SIGN_BANDS];
} cob_sign_row;
typedef struct {
    union {
        uint64_t codes[COB_SIGN_COLS];
        uint32_t short_codes[COB_SIGN_COLS];
    };
    uint16_t head[COB_SIGN_BANDS][COB_SIGN_GROUPS];
    cob_sign_row rows[];
} cob_sign_index;

/* Long same-sign runs already have their own guard. Highly biased
   keys also occur frequently in zero padding. */
static inline int cob_sign_mixed(uint64_t a)
{
    const int ones = __builtin_popcountll(a);
    return ones >= COB_SIGN_SAMPLES / 8 && ones <= COB_SIGN_SAMPLES - COB_SIGN_SAMPLES / 8;
}

static inline size_t cob_sign_bucket(uint64_t a, int j, unsigned mask)
{
    const unsigned key = (a >> (j * COB_SIGN_BITS)) & ((1u << COB_SIGN_BITS) - 1);
    return (key ^ (0u - (key >> (COB_SIGN_BITS - 1)))) & mask;
}

extern int cob_sme_column_signs(const float *b, size_t ldb, size_t n, uint64_t *out);

/* SRI shifts older signs right and copies the new sign into bit 31. */
static inline uint64_t cob_sign_row_bits(const float *x)
{
    uint32x4_t bits = vdupq_n_u32(0);
#pragma clang loop unroll(full)
    for (int p = 0; p < COB_SIGN_BITS; p++)
        bits = vsriq_n_u32(vreinterpretq_u32_f32(vld1q_f32(x + 4 * p)), bits, 1);
    bits = vshrq_n_u32(bits, 32 - COB_SIGN_BITS);
    uint64_t a = 0;
    for (int j = 0; j < 4; j++) a |= (uint64_t)bits[j] << (COB_SIGN_BITS * j);
    return a;
}

/* Count differences outside the 48 central signs we already compared.
   The 80 terms on the right can rule out a match on their own. */
static inline unsigned cob_sign_changes(const float *a, const float *b, size_t ldb, size_t count)
{
    uint32x4_t miss = vdupq_n_u32(0);
#pragma clang loop unroll_count(8)
    for (size_t t = 0; t < count; t += 4) {
        const float *row = b + t * ldb;
        const float32x4_t y = {row[0], row[ldb], row[2 * ldb], row[3 * ldb]};
        uint32x4_t changes =
            veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + t)), vreinterpretq_u32_f32(y));
        miss = vsraq_n_u32(miss, changes, 31);
    }
    return vaddvq_u32(miss);
}

static __attribute__((noinline)) int cob_sign_confirm(const float *a, const float *b, size_t ldb,
                                                      unsigned bits)
{
    /* The hash starts at 3K/8. For K >= 512, the interval from
       64 terms before it to 128 terms after it is always in bounds. */
    const int flipped = bits > COB_SIGN_SAMPLES / 2;
    unsigned diff = bits + cob_sign_changes(a + COB_SIGN_SAMPLES, b + COB_SIGN_SAMPLES * ldb,
                                           ldb, 128 - COB_SIGN_SAMPLES);
    if ((flipped ? 128 - diff : diff) > 44) return 0;
    a -= 64;
    b -= 64 * ldb;
    diff += cob_sign_changes(a, b, ldb, 64);
    if ((flipped ? 192 - diff : diff) > 44) return 0;

    /* Only surviving pairs need the check for zero padding. */
    uint32x4_t active = vdupq_n_u32(0);
#pragma clang loop unroll_count(8)
    for (size_t t = 0; t < 192; t += 4) {
        const float *row = b + t * ldb;
        const float32x4_t x = vld1q_f32(a + t);
        const float32x4_t y = {row[0], row[ldb], row[2 * ldb], row[3 * ldb]};
        active = vsubq_u32(active, vandq_u32(vcgtzq_f32(vabsq_f32(x)), vcgtzq_f32(vabsq_f32(y))));
    }
    return vaddvq_u32(active) >= 96;
}

static inline int cob_sign_match(const cob_sign_index *tab, uint64_t other, const float *a,
                                 size_t lda, const float *b, size_t ldb, unsigned mask)
{
    if (!cob_sign_mixed(other)) return 0;
    for (int h = 0; h < COB_SIGN_BANDS; h++) {
        const int col = cob_sign_bucket(other, h, mask);
        for (unsigned id = tab->head[h][col]; id; id = tab->rows[id - 1].chain[h]) {
            const uint64_t diff = tab->rows[id - 1].bits ^ other;
            int bits = __builtin_popcountll(diff);
            if ((bits <= 12 || bits >= COB_SIGN_SAMPLES - 12) &&
                cob_sign_confirm(a + (id - 1) * lda, b, ldb, bits))
                return 1;
        }
    }
    return 0;
}

/* Estimate the size of sustained products over the same region.
   The row and column with the largest sampled norms bound every
   short dot in this window by Cauchy-Schwarz. */
static inline int cob_sign_strong(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                  const float *b, size_t ldb)
{
    enum { width = 16 };
    const size_t start = (k * 3) / 8;
    /* Extrapolate the sample to K. At larger depth skip this
       prefilter and look for matching signs unconditionally. */
    const float limit = (float)width * 320.f / (float)k;
    float32x4_t largest = vdupq_n_f32(0.f);
    float mx = 0.f;
    for (size_t i = 0; i < m; i++) {
        const float *row = a + i * lda + start;
        const float32x4x4_t v = vld1q_f32_x4(row);
        const float32x4_t x = vmulq_f32(v.val[0], v.val[0]);
        const float32x4_t y = vmulq_f32(v.val[1], v.val[1]);
        const float32x4_t z = vmulq_f32(v.val[2], v.val[2]);
        const float32x4_t t = vmulq_f32(v.val[3], v.val[3]);
        float32x4_t e = vaddq_f32(vaddq_f32(x, y), vaddq_f32(z, t));
        float e1 = vaddvq_f32(e);
        mx = mx > e1 ? mx : e1;
        if (mx > width * 0.375f) return 1;
    }
    if (mx * width < limit * limit) return 0;
    for (size_t j = 0; j < n; j += 16) {
        const size_t col = j + 16 <= n ? j : n - 16;
        float32x4_t x = vdupq_n_f32(0.f), y = x, z = x, t = x;
#pragma clang loop unroll_count(4)
        for (size_t p = 0; p < width; p++) {
            float32x4x4_t v = vld1q_f32_x4(b + (start + p) * ldb + col);
            x = vfmaq_f32(x, v.val[0], v.val[0]);
            y = vfmaq_f32(y, v.val[1], v.val[1]);
            z = vfmaq_f32(z, v.val[2], v.val[2]);
            t = vfmaq_f32(t, v.val[3], v.val[3]);
        }
        largest = vmaxq_f32(largest, vmaxq_f32(vmaxq_f32(x, y), vmaxq_f32(z, t)));
    }
    return vmaxvq_f32(largest) * mx >= limit * limit;
}

/* Build a short exact key for each line. Only matching keys read the
   rest of a window. Normalize opposite signs to the same bucket. */
extern int cob_sme_window_signs(const float *b, size_t ldb, size_t n, uint32_t *out);

enum { COB_PREFIX_GROUP = 4, COB_WINDOW_MIN = 3072 };

static inline uint32_t cob_window_key(uint32_t bits)
{
    return bits ^ ((0u - (bits & 1u)) & ((1u << 16) - 1u));
}

static inline uint32_t cob_window_row(const float *a)
{
    uint32x4_t bits = vdupq_n_u32(0);
#pragma clang loop unroll(full)
    for (int p = 0; p < COB_PREFIX_GROUP; ++p)
        bits = vsriq_n_u32(vreinterpretq_u32_f32(vld1q_f32(a + p * 4)), bits, 1);
    bits = vshrq_n_u32(bits, 32 - COB_PREFIX_GROUP);
    uint32_t result = 0;
    for (int q = 0; q < 4; ++q) result |= bits[q] << (q * COB_PREFIX_GROUP);
    return cob_window_key(result);
}

static __attribute__((noinline)) int cob_window_confirm(const float *row, const float *col,
                                                        size_t stride)
{
    /* The 16-term key is inside an 80-term confirmation window.
       All probes leave 64 terms on each side of the starting index. */
    row -= 16;
    col -= 16 * stride;
    uint32x4_t diff = vdupq_n_u32(0), neg = diff, used = diff;
#pragma clang loop unroll_count(4)
    for (int p = 0; p < 80; p += 4) {
        const float *q = col + p * stride;
        const float32x4_t x = vld1q_f32(row + p);
        const float32x4_t y = {q[0], q[stride], q[2 * stride], q[3 * stride]};
        const uint32x4_t u = vreinterpretq_u32_f32(x), v = vreinterpretq_u32_f32(y);
        neg = vsraq_n_u32(neg, u, 31);
        used = vsubq_u32(used, vandq_u32(vcgtzq_f32(vabsq_f32(x)), vcgtzq_f32(vabsq_f32(y))));
        diff = vsraq_n_u32(diff, veorq_u32(u, v), 31);
    }
    const int ones = (int)vaddvq_u32(neg), hits = (int)vaddvq_u32(diff);
    return ones >= 8 && ones <= 72 && (hits <= 10 || hits >= 70) && vaddvq_u32(used) >= 24;
}

static inline unsigned cob_window_index(uint32_t v)
{
    return ((v >> 11) ^ v) & (COB_SIGN_GROUPS - 1);
}

static inline int cob_window_find(cob_sign_index *tab, uint32_t key, const float *a, size_t lda,
                                  const float *b, size_t ldb)
{
    unsigned v = cob_window_index(key);
    for (unsigned id = tab->head[0][v]; id; id = tab->rows[id - 1].chain[0])
        if (tab->rows[id - 1].bits == key && cob_window_confirm(a + (id - 1) * lda, b, ldb))
            return 1;
    return 0;
}

/* The central check can miss cancellation confined to one part of
   the reduction. Screen additional short windows on the cheaper side.
   Follow up if any magnitude exceeds 1/2 or at least 15 out of 16
   reach 1/4. These thresholds estimate risk without bounding it. */
static inline int cob_window_probe(const float *row)
{
    float32x4x4_t v = vld1q_f32_x4(row);
    float32x4_t peak = vabsq_f32(v.val[0]);
    uint32x4_t seen = vdupq_n_u32(0);
    for (int q = 0; q < 4; ++q) {
        float32x4_t x = vabsq_f32(v.val[q]);
        peak = vmaxq_f32(peak, x);
        seen = vsubq_u32(seen, vcgeq_f32(x, vdupq_n_f32(.25f)));
    }
    return vmaxvq_f32(peak) > .5f || vaddvq_u32(seen) >= 15;
}

static int cob_window_columns(size_t n, const float *b, size_t ldb)
{
    /* Inspect the same 16 positions in every column. */
    if (n < 4) {
        for (size_t j = 0; j < n; ++j) {
            unsigned active = 0;
            for (size_t p = 0; p < 16; ++p) {
                float term = __builtin_fabsf(b[p * ldb + j]);
                if (term > .5f) return 1;
                active += term >= .25f;
            }
            if (active >= 15) return 1;
        }
        return 0;
    }
    const float32x4_t threshold = vdupq_n_f32(.25f);
    float32x4_t largest = vdupq_n_f32(0.f);
    uint32x4_t most = vdupq_n_u32(0);
    for (size_t j = 0; j < n; j += 4) {
        uint32x4_t found = vdupq_n_u32(0);
        const float *col = b + (j + 4 <= n ? j : n - 4);
#pragma clang loop unroll_count(4)
        for (size_t p = 0; p < 16; ++p) {
            float32x4_t term = vabsq_f32(vld1q_f32(col + p * ldb));
            largest = vmaxq_f32(largest, term);
            found = vsubq_u32(found, vcgeq_f32(term, threshold));
        }
        most = vmaxq_u32(most, found);
    }
    return vmaxvq_f32(largest) > .5f || vmaxvq_u32(most) >= 15;
}

static int cob_window_worth(size_t m, size_t n, const float *a, size_t lda, const float *b,
                            size_t ldb)
{
    if (b && m > n) return cob_window_columns(n, b, ldb);
    for (size_t i = 0; i < m; ++i)
        if (cob_window_probe(a + i * lda)) return 1;
    return 0;
}

/* For up to four columns, compare the keys directly. As in the
   index below, a zero key never qualifies for confirmation. */
static int cob_window_few(size_t m, size_t n, const float *a, size_t lda, const float *b,
                          size_t ldb)
{
    if (n == 1 && ldb == 1) {
        const uint32_t key = cob_window_row(b);
        if (!key) return 0;
        for (size_t i = 0; i < m; ++i) {
            const float *row = a + i * lda;
            if (cob_window_row(row) == key && cob_window_confirm(row, b, 1)) return 1;
        }
        return 0;
    }
    uint32_t keys[4] = {0};
    for (size_t j = 0; j < n; ++j) {
        float values[16];
        for (size_t p = 0; p < 16; ++p) values[p] = b[p * ldb + j];
        keys[j] = cob_window_row(values);
    }
    const uint32x4_t targets = vld1q_u32(keys);
    for (size_t i = 0; i < m; ++i) {
        const float *row = a + i * lda;
        const uint32_t key = cob_window_row(row);
        if (key && vmaxvq_u32(vceqq_u32(vdupq_n_u32(key), targets))) {
            for (size_t j = 0; j < n; ++j)
                if (keys[j] == key && cob_window_confirm(row, b + j, ldb)) return 1;
        }
    }
    return 0;
}

static int cob_sign_extra(int check, cob_sign_index *tab, size_t m, size_t n, const float *a,
                          size_t lda, const float *b, size_t ldb)
{
    if (check && !cob_window_worth(m, n, a, lda, b, ldb)) return 0;
    if (!tab) return cob_window_few(m, n, a, lda, b, ldb);
    memset(tab->head, 0, sizeof(tab->head[0]));
    for (size_t i = 0; i < m; ++i) {
        uint32_t line = cob_window_row(a + i * lda);
        if (!line) continue;
        cob_sign_row *row = tab->rows + i;
        unsigned v = cob_window_index(line);
        if (!b && cob_window_find(tab, line, a, lda, a + i * lda, 1)) return 1;
        row->bits = line;
        row->chain[0] = tab->head[0][v];
        tab->head[0][v] = i + 1;
    }
    if (!b) return 0;
    for (size_t j = 0; j < n; j += COB_SIGN_COLS) {
        const size_t width = n - j < COB_SIGN_COLS ? n - j : COB_SIGN_COLS;
        if (!cob_sme_window_signs(b + j, ldb, width, tab->short_codes)) return 1;
        for (size_t t = 0; t < width; ++t) {
            uint32_t line = cob_window_key(tab->short_codes[t]);
            if (cob_window_find(tab, line, a, lda, b + j + t, ldb)) return 1;
        }
    }
    return 0;
}

static int cob_sign_windows(cob_sign_index *tab, size_t m, size_t n, size_t k, const float *a,
                            size_t lda, const float *b, size_t ldb)
{
    if (k < COB_WINDOW_MIN) return 0;
    /* A Gram matrix needs only the contiguous row keys. Use denser
       sampling there. On very long products also compare every fourth
       key unconditionally, since smaller terms can accumulate error.
       Odd steps vary the phase relative to power-of-two blocks. */
    for (size_t p = 64, q = 0;; ++q) {
        const int check = b && (k < 16384 || (q % 4 != 1));
        if (cob_sign_extra(check, tab, m, n, a + p, lda, b ? b + p * ldb : NULL, ldb)) return 1;
        if (p == k - 64) break;
        const size_t step = b ? 1511 : 281;
        p = p + step < k - 64 ? p + step : k - 64;
    }
    return 0;
}

static int cob_sign_pairs(size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b,
                          size_t ldb)
{
    /* The small-column path uses only the additional windows. Keep
       the usual chunk boundaries for taller products. */
    if (n <= 4 && k >= COB_WINDOW_MIN && m <= COB_SIGN_CHUNK)
        return cob_sign_windows(NULL, m, n, k, a, lda, b, ldb);
    const size_t start = (k * 3) / 8;
    if (k <= 2560 && !cob_sign_strong(m, n, k, a, lda, b, ldb)) return 0;
    /* Shorter keys are affordable with a small number of rows. A
       16-bit list uses one-based row offsets within each chunk. */
    const unsigned mask = m < 128 ? 127 : COB_SIGN_GROUPS - 1;
    cob_sign_index *tab =
        malloc(sizeof(*tab) + (m < COB_SIGN_CHUNK ? m : COB_SIGN_CHUNK) * sizeof(cob_sign_row));
    if (!tab) return 1; /* A conservative choice on allocation failure. */
    int match = 0;
    for (size_t begin = 0; begin < m && !match; begin += COB_SIGN_CHUNK) {
        size_t height = (m - begin < COB_SIGN_CHUNK ? m - begin : COB_SIGN_CHUNK);
        if (m < 5 || n < 16) {
            match = cob_sign_windows(tab, height, n, k, a + begin * lda, lda, b, ldb);
            continue;
        }
        memset(tab->head, 0, sizeof(tab->head));
        for (size_t i = 0; i < height; ++i) {
            uint64_t line = cob_sign_row_bits(a + (i + begin) * lda + start);
            if (!cob_sign_mixed(line)) continue;
            cob_sign_row *row = tab->rows + i;
            row->bits = line;
            for (int j = 0; j < COB_SIGN_BANDS; j++) {
                size_t v = cob_sign_bucket(line, j, mask);
                row->chain[j] = tab->head[j][v];
                tab->head[j][v] = i + 1;
            }
        }
        for (size_t j = 0; j < n && !match; j += COB_SIGN_COLS) {
            const size_t width = n - j < COB_SIGN_COLS ? n - j : COB_SIGN_COLS;
            const float *column = b + start * ldb + j;
            if (!cob_sme_column_signs(column, ldb, width, tab->codes)) {
                free(tab);
                return 1;
            }
            for (size_t t = 0; t < width; ++t) {
                match = cob_sign_match(tab, tab->codes[t], a + begin * lda + start, lda, column + t,
                                       ldb, mask);
                if (match) break;
            }
        }
        if (!match) match = cob_sign_windows(tab, height, n, k, a + begin * lda, lda, b, ldb);
    }
    free(tab);
    return match;
}

/* A dot can cancel inside each Gram block. Compare signs between
   distinct rows. A single reversal changes at most one adjacent
   pair in each of the four interleaved bands. Index the first and
   last twelve signs separately so at least one key survives. */
static int cob_sign_gram(size_t m, size_t k, const float *a, size_t lda)
{
    /* The Gram workspace cap and minimum depth limit the row count.
       Keep the one-based chain check local as well. */
    if (m > COB_SIGN_CHUNK) return 1;
    cob_sign_index *tab = malloc(sizeof(*tab) + m * sizeof(cob_sign_row));
    if (!tab) return 1;
    memset(tab->head, 0, 2 * sizeof(tab->head[0]));
    for (size_t i = 0; i < m; i++) {
        uint64_t line = cob_sign_row_bits(a + i * lda + (3 * k) / 8);
        if (!cob_sign_mixed(line)) continue;
        cob_sign_row *row = tab->rows + i;
        row->bits = line;
        for (int h = 0; h < 2; h++) {
            uint64_t key = 0;
            for (int j = 0; j < COB_SIGN_BANDS; j++)
                key |= ((line >> (j * COB_SIGN_BITS + h * (COB_SIGN_BITS - 3))) & 7) << (3 * j);
            unsigned v = cob_sign_bucket(key, 0, COB_SIGN_GROUPS - 1);
            for (unsigned id = tab->head[h][v]; id; id = tab->rows[id - 1].chain[h]) {
                uint64_t diff = tab->rows[id - 1].bits ^ line;
                /* Exclude the three joins between bands. */
                const uint64_t changes = (diff ^ (diff >> 1)) & UINT64_C(0x7ff7ff7ff7ff);
                if (__builtin_popcountll(changes) <= 4) {
                    free(tab);
                    return 1;
                }
            }
            row->chain[h] = tab->head[h][v];
            tab->head[h][v] = i + 1;
        }
    }
    int result = cob_sign_windows(tab, m, 0, k, a, lda, NULL, 0);
    free(tab);
    return result;
}
