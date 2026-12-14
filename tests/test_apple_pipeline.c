/* Independent strides, partial panels, and both sides of the SME buffer
   boundaries. Small dyadic inputs keep the mixed and positive sums exact in
   FP32. Coprime periods allow a cheap check of every output, even at long K. */
#include "cob_gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

extern int cob_sgemm_sme_fused_tiles(int, int, int, const float *, int, const float *, int, float *,
                                     int);

extern int cob_sgemm_sme_fixed(int, int, int, const float *, int, const float *, int, float *,
                               int, int, float, float);

extern int cob_sgemm_sme_classical(int, int, int, const float *, int, const float *, int, float *,
                                   int, int);

extern int cob_sme_gram(size_t, size_t, const float *, size_t, const float *, size_t, float *,
                        size_t, double *);

extern int cob_sme_column_signs(const float *, size_t, size_t, uint64_t *);
extern int cob_sme_column_mass(const float *, size_t, size_t, size_t, float, unsigned);
extern int cob_sme_window_signs(const float *, size_t, size_t, uint32_t *);

enum fixture { MIXED, POSITIVE, PARALLEL, FUSED, PERIODIC, NEAR_ONE, SEPARATE, SWAPPED, BANDS,
               SPLIT_ROWS, PULSES, SIGNED_PULSES, PREFIX, COLUMN, BIASED, HALFWAY, HALF_VECTOR, HALF_ROW, LATE };

enum { rows = 17, cols = 19, guard = 29 };
static size_t cases_run;

static float *matrix(size_t size)
{
    float *p = malloc((size + 2 * guard) * sizeof(*p));
    if (!p) exit(EXIT_FAILURE);
    for (size_t i = 0; i < size + 2 * guard; ++i) p[i] = NAN;
    return p + guard;
}

static int intact(const float *p, size_t size)
{
    for (int i = 0; i < guard; ++i)
        if (!isnan(p[i - guard]) || !isnan(p[size + i])) return 0;
    return 1;
}

static float value(int i, int p, int positive)
{
    int v = (p * (13 + i) + 71 * i + p / 23) % 15;
    return (v - (positive ? 0 : 7)) / 16.0f;
}

static float operand(enum fixture kind, int index, int p, int k, int right)
{
    switch (kind) {
    case MIXED: {
        /* Use many distinct magnitudes on the left. Otherwise the input
           check for repeats can route every long case to the wide sum.
           Integer numerators stay below 2^24 even at the largest depth. */
        uint32_t key = (unsigned)p * 0x9e3779b9u + (unsigned)index * 0x85ebca6bu;
        if (right) key ^= 0x3c6ef372u;
        uint32_t v = (key ^ (key >> 16)) * 0x7feb352du;
        int sign = (v >> 31) ? -1 : 1;
        return right ? sign * .5f : sign * (1 + (p * 199 + index * 47) % 509) / 1024.f;
    }
    case BIASED: {
        /* Use independent positive values with many magnitudes. */
        uint32_t v = (unsigned)p * (right ? 0x85ebca6bu : 0x9e3779b9u) + 71u * index;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        return (v >> 9) * 0x1p-23f;
    }
    case HALF_ROW:
    case HALF_VECTOR:
    case HALFWAY: {
        /* Choose each increment halfway between successive results
           in a linear chain. Ties round up to an exact integer. */
        int scale = 1;
        while (scale <= p) scale *= 2;
        if (!right) return kind == HALF_ROW ? .5f : 1.f;
        const float y = 1.f - scale * 0x1p-25f;
        return kind == HALF_VECTOR ? y * .5f : y;
    }
    case LATE:
        if (!right) return p < 8 ? 0.f : 1.f - (p & 3) * 0x1p-10f;
        return index == 0 ? 1.f - 0x1p-16f : (float)(p < 32);
    case COLUMN:
        if (!right) return 1.f;
        return index == 0 ? 1.f - 0x1p-17f : 0.f;
    case PREFIX: {
        const int stop = k < 1024 ? 513 : 768;
        if (!right) return p < stop ? 1.f : 0.f;
        return p < stop ? 1.f - 0x1p-17f : .9375f + (p - stop) * 0x1p-18f;
    }
    case PULSES:
        if (!right) return 1.f;
        return p % 5 == 0 ? .9998f : .00182f;
    case SIGNED_PULSES:
        if (!right) return p < k / 2 ? 1.f : -1.f;
        return p % 7 == 0 ? .9399f : .00087f;
    case NEAR_ONE:
        return right ? (k > 1024 ? 1.f - 0x1p-19f : 1.f - 0x1p-17f) : 1.f;
    case SEPARATE:
    case SWAPPED:
        if (right == (kind == SEPARATE)) return p < k / 2 ? 1.f : 0.f;
        return p < k / 2 ? 0x1p-15f : 1.f;
    case SPLIT_ROWS:
        if (right) return p < k / 2 ? 0.f : 1.f - 0x1p-17f;
        return (index == 7) == (p < k / 2) ? 1.f : 0.f;
    case BANDS:
        if (right) return p < k / 2 ? .25f : (float)(-.25 / .35);
        return p < k / 2 ? 1.f : .35f;
    case PARALLEL:
        return right ? 10923.f / 16384 : .75f;
    case PERIODIC:
        if (right) return (p % 2 ? -10923.f : 10923.f) / 16384;
        return p % 4 == 1 ? 0.f : (p % 2 ? -.75f : .75f);
    default:
        return value(index, right ? k - 1 - p : p, kind == POSITIVE);
    }
}

static int check(int m, int n, int k, int pad, enum fixture kind)
{
    ++cases_run;
    const int lda = k + 3 * pad, ldb = n + 5 * pad, ldc = n + 7 * pad;
    const size_t na = (size_t)m * lda, nb = (size_t)k * ldb, nc = (size_t)m * ldc;
    float *a = matrix(na), *b = matrix(nb), *c = matrix(nc);
    float *a0 = matrix(na), *b0 = matrix(nb);
    double ref[rows][cols] = {{0}};
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
            a[(size_t)i * lda + p] = operand(kind, i % rows, p, k, 0);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j)
            b[(size_t)p * ldb + j] = operand(kind, kind == COLUMN || kind == LATE ? j : j % cols,
                                             p, k, 1);
    memcpy(a0, a, na * sizeof(*a));
    memcpy(b0, b, nb * sizeof(*b));
    for (int i = 0; i < rows && i < m; ++i)
        for (int j = 0; j < cols && j < n; ++j)
            for (int p = 0; p < k; ++p)
                ref[i][j] += (double)a[(size_t)i * lda + p] * b[(size_t)p * ldb + j];

    int ok = 1;
    for (int pass = 0; pass < 2 && ok; ++pass) {
        if (kind == FUSED) {
            if (!cob_sgemm_sme_fused_tiles(m, n, k, a, lda, b, ldb, c, ldc)) {
                ok = 0;
                break;
            }
        } else {
            cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
        }
        ok = intact(a, na) && intact(b, nb) && intact(c, nc) && !memcmp(a, a0, na * sizeof(*a)) &&
             !memcmp(b, b0, nb * sizeof(*b));
        for (int i = 0; i < m && ok; ++i) {
            for (int j = 0; j < n && ok; ++j) {
                float actual = c[(size_t)i * ldc + j];
                double expected = kind == COLUMN && j > 0 ? 0. : ref[i % rows][j % cols];
                if (kind == LATE && j > 0) expected = ref[i % rows][1];
                int approximate = kind == PERIODIC || kind == NEAR_ONE || kind == BANDS ||
                                  kind == PULSES || kind == SIGNED_PULSES || kind == BIASED ||
                                  kind == HALFWAY || kind == HALF_VECTOR || kind == HALF_ROW ||
                                  kind == LATE;
                if (approximate ? !(fabs(actual - expected) <= .002) : actual != (float)expected) {
                    fprintf(stderr, "at (%d,%d) got %g, expected %g\n", i, j, actual, expected);
                    ok = 0;
                }
            }
            for (int j = n; j < ldc; ++j)
                if (!isnan(c[(size_t)i * ldc + j])) ok = 0;
        }
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    free(a0 - guard);
    free(b0 - guard);
    if (!ok) fprintf(stderr, "SME pipeline failed on %d x %d x %d, pad %d\n", m, n, k, pad);
    return ok;
}

/* M4 must not contaminate the subtraction M1 - M2 in C22. With the
   identity on the left, check every entry, including off-diagonal zeros.
   Moving the large term to B11 also checks the public sparse fallback. */
static int check_cancellation(void)
{
    ++cases_run;
    enum { n = 2560, h = n / 2, ld = n + 3 };
    const size_t size = (size_t)n * ld;
    float *a = matrix(size), *b = matrix(size), *c = matrix(size);
    for (int i = 0; i < n; ++i) {
        memset(a + i * ld, 0, n * sizeof(float));
        memset(b + i * ld, 0, n * sizeof(float));
        a[i * ld + i] = 1.f;
    }
    b[h * ld + h] = 1.f;
    int ok = 1;
    for (int pass = 0; pass < 3 && ok; ++pass) {
        b[h * ld] = pass == 2 ? 0.f : 0x1p26f;
        b[0] = pass == 2 ? 0x1p26f : 0.f;
        for (size_t i = 0; i < size; ++i) c[i] = NAN;
        if (pass == 0)
            ok = cob_sgemm_sme_fused_tiles(n, n, n, a, ld, b, ld, c, ld);
        else
            cob_sgemm_rowmajor(n, n, n, a, ld, b, ld, c, ld);
        for (int i = 0; i < n && ok; ++i) {
            for (int j = 0; j < ld; ++j) {
                size_t pos = (size_t)i * ld + j;
                if (j < n ? c[pos] != b[pos] : !isnan(c[pos])) {
                    fprintf(stderr, "Cancellation test %d at (%d,%d) got %g, expected %g\n", pass,
                            i, j, c[pos], b[pos]);
                    ok = 0;
                    break;
                }
            }
        }
        ok = ok && intact(a, size) && intact(b, size) && intact(c, size);
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* A single occupied row can escape the correlation sample. The product
   of these dyadic fractions is exact over a 1024-term sum in FP32. */
static int check_isolated_row(void)
{
    ++cases_run;
    enum { n = 256, k = 2048 };
    float *a = matrix(n * k), *b = matrix(k * n), *c = matrix(n * n);
    memset(a, 0, n * k * sizeof(float));
    for (int j = 0; j < k; ++j) a[j] = 5.f / 16;
    for (int j = 0; j < k * n; ++j) b[j] = 3277.f / 16384;
    cob_sgemm_rowmajor(n, n, k, a, k, b, n, c, n);
    int ok = intact(a, n * k) && intact(b, k * n) && intact(c, n * n);
    for (int i = 0; i < n * n && ok; ++i)
        if (c[i] != (i < n ? 128.0078125f : 0.f)) ok = 0;
    if (!ok) fprintf(stderr, "Isolated row first entry %.9g, expected 128.0078125\n", c[0]);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* An unsampled pair of nearly constant vectors among mixed signs can
   round thousands of times in the same direction. Check all four pairs. */
static int check_outlier(int n, int k, int row, int col, int mode, int pad)
{
    ++cases_run;
    const int m = mode == 6 ? 1 : (mode == 5 ? 32 : 67);
    const int lda = k + pad, ldb = n + 3 * pad, ldc = n + 7 * pad;
    float *a = matrix(m * lda), *b = matrix(k * ldb), *c = matrix(m * ldc);
    double ref[2][2] = {{0}};
    for (int p = 0; p < k; ++p) {
        float x[2] = {((p * 43 + 17) % 509 - 256) / 512.f, 1.f};
        float y[2] = {((p * 79 + 41) % 503 - 249) / 512.f, 1.f - 0x1p-17f};
        if (mode == 1) {
            /* The only shared vector is invisible to sampled pairs.
               It has no short run of repeated magnitudes. */
            uint32_t v = (unsigned)p * UINT32_C(0x9e3779b9) + 71u;
            v = (v ^ (v >> 16)) * UINT32_C(0x7feb352d);
            x[1] = y[1] = (v >> 8) * 0x1p-23f - 1.f;
        } else if (mode == 2) {
            /* A 448-term plateau with ordinary entries at both ends. */
            if (p < 64 || p >= 512) {
                x[1] = x[0];
                y[1] = y[0];
            } else {
                y[1] = p < 475 ? 1.f - 0x1p-16f : -.999f;
            }
        } else if (mode == 3) {
            /* The last column alone invalidates the half-sized prefix. */
            x[0] = x[1] = 1.f;
            y[0] = .5f;
            y[1] = operand(HALFWAY, 0, p, k, 1);
        } else if (mode == 4) {
            /* Every other product rounds upward in one hidden dot. */
            x[1] = p % 2 ? x[0] : 1.f - 0x1p-16f;
            y[1] = p % 2 ? y[0] : 1.f - 0x1p-16f;
        } else if (mode == 5) {
            /* The ramps cancel. A small positive offset should survive. */
            x[0] = x[1] = 1.f;
            y[0] = y[1] = (p < k / 2 ? p : k / 2 - p) * 0x1p-10f + 0x1p-17f;
        } else if (mode == 6) {
            /* Only one column is correlated, after a mixed prefix. */
            const int d = 1 + p % 4;
            x[1] = p < 32 ? x[0] : 1.f - d * 0x1p-24f;
            y[1] = p < 32 ? 0.f : 1.f - (64 - d) * 0x1p-24f;
        }
        for (int i = 0; i < m; ++i) a[i * lda + p] = x[i == row];
        for (int j = 0; j < n; ++j) b[p * ldb + j] = y[j == col];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) ref[i][j] += (double)x[i] * y[j];
    }
    for (int i = 0; i < m * ldc; ++i) c[i] = NAN;
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    int ok = intact(a, m * lda) && intact(b, k * ldb) && intact(c, m * ldc);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            if (!(fabs(c[i * ldc + j] - ref[i == row][j == col]) <= .002)) ok = 0;
    if (mode == 1 && c[row * ldc + col] != (float)ref[1][1]) ok = 0;
    for (int i = 0; i < m; ++i)
        for (int j = n; j < ldc; ++j)
            if (!isnan(c[i * ldc + j])) ok = 0;
    if (!ok) fprintf(stderr, "Outlier at (%d,%d) got %.9g, expected %.9g\n", row, col,
                     c[row * ldc + col], ref[1][1]);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* An unsampled column can be the only source of large rounding
   errors. The patterns include an odd-length alternating column,
   small decrements near one, and four repeating products. */
static int check_periodic_column(int kind)
{
    ++cases_run;
    const int m = kind ? 16 : 1, n = kind ? 64 : 128, k = kind ? 16384 : 8191;
    const float step = 0x1p-17f;
    const float x[] = {-1.f, .5f, .875f, 1.f};
    const float y[] = {-1.f + step, .5f, .5f - 32 * step, 1.f - 12 * step};
    const float delta[] = {1, 4, 8, 12};
    float *a = matrix(m * k), *b = matrix(k * n), *c = matrix(m * n);
    double ref[2] = {0};
    for (int p = 0; p < k; ++p) {
        float left = kind == 2 ? x[p % 4] : 1.f;
        float rest = (p + 1) * 0x1p-13f;
        for (int i = 0; i < m; ++i) a[i * k + p] = left;
        if (kind == 2) {
            b[p * n] = y[p % 4];
            float u = (p + 1) * 0x1p-14f;
            rest = copysignf((u * u) * (u * u), left);
        } else if (kind == 1) {
            b[p * n] = p % 256 == 0 ? -.125f : 1.f - delta[p % 4] * step;
            rest = p ? (p + 1) * 0x1p-14f : -.125f;
        } else {
            b[p * n] = p % 2 ? 0.f : 1.f - 0x1p-18f;
        }
        for (int j = 1; j < n; ++j) b[p * n + j] = rest;
        ref[0] += (double)left * b[p * n];
        ref[1] += (double)left * rest;
    }
    cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
    int ok = intact(a, m * k) && intact(b, k * n) && intact(c, m * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            if (!(fabs(c[i * n + j] - ref[j != 0]) <= .002)) ok = 0;
    if (!ok) fprintf(stderr, "Periodic case %d got %.9g, expected %.9g\n", kind, c[0], ref[0]);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Once a sum reaches 256, adding 1 - 2^-16 to an integer ties
   upward. A single chain misses this case by 195 / 65536. Test the
   actual packed kernel even if the public input check widens the dot. */
enum tie_case { STRIP_TIE, BOTTOM_TIE, INTERIOR_TIE };

static int check_edge_ties(int m, int n, enum tie_case kind)
{
    ++cases_run;
    enum { k = 511 };
    float *a = matrix((size_t)m * k);
    float *b = matrix((size_t)n * k);
    float *c = matrix((size_t)m * n);
    double sums[2] = {0};
    for (int i = 0; i < m; ++i) {
        const float x = kind == BOTTOM_TIE && i < m - m % 16 ? .125f : 1.f;
        for (int p = 0; p < k; ++p) a[(size_t)i * k + p] = x;
    }
    for (int p = 0; p < k; ++p) {
        const float r = .5f + (p % 8) * .0625f;
        const int gap = p < 32 || (p >= 113 && p < 121) || (p >= 354 && p < 362) || p >= k - 8;
        const float plain = ((p + 1) / 32) % 2 ? -r : r;
        const float edge = gap ? r : p < 300 ? 1.f : 1.f - 0x1p-16f;
        sums[0] += plain;
        sums[1] += edge;
        for (int j = 0; j < n; ++j) b[(size_t)p * n + j] = j == n - 1 ? edge : plain;
    }
    /* Full tiles need the public input check to select the wider sum. */
    const int first = kind == INTERIOR_TIE;
    int ok = first || cob_sgemm_sme_classical(m, n, k, a, k, b, n, c, n, 2048);
    for (int pass = first; pass < 2 && ok; ++pass) {
        if (pass) {
            for (size_t t = 0; t < (size_t)m * n; ++t) c[t] = NAN;
            cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
        }
        for (int i = 0; i < m && ok; ++i) {
            for (int j = 0; j < n; ++j) {
                double expected = sums[j == n - 1] * a[(size_t)i * k];
                if (!(fabs(c[(size_t)i * n + j] - expected) <= .002)) {
                    fprintf(stderr, "Rounding on %d by %d edge at (%d,%d), pass %d\n", m, n, i, j,
                            pass);
                    ok = 0;
                    break;
                }
            }
        }
        ok = ok && intact(a, (size_t)m * k) && intact(b, (size_t)n * k) && intact(c, (size_t)m * n);
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Only the last column reaches the cutoff. Padded lanes would
   cause a false positive if an incomplete vector read the next row. */
static int check_mass(size_t n)
{
    ++cases_run;
    const size_t stride = n + 3;
    float *b = matrix(64 * stride);
    const float below = nextafterf(.5f, 0.f);
    for (size_t p = 0; p < 64; ++p) {
        float *row = b + p * stride;
        for (size_t j = 0; j < stride; ++j) row[j] = j < n ? below : 1.f;
        if (p < 47) row[n - 1] = p % 2 ? .5f : -.5f;
    }
    int ok = !cob_sme_column_mass(b, stride, n, 64, .5f, 48);
    b[63 * stride + n - 1] = -.5f;
    ok = ok && cob_sme_column_mass(b, stride, n, 64, .5f, 48) && intact(b, 64 * stride);
    if (!ok) fprintf(stderr, "Magnitude count mismatch at width %zu\n", n);
    free(b - guard);
    return ok;
}

/* Check all twelve positions of each of the four interleaved bands,
   including the inactive lanes of the final vector. */
static int check_signs(size_t n)
{
    ++cases_run;
    size_t stride = n + 3, padded = (n + 15) / 16 * 16;
    float *b = matrix(48 * stride);
    uint64_t *bits = malloc((padded + 2) * sizeof(*bits));
    uint32_t *keys = malloc((padded + 2) * sizeof(*keys));
    if (!bits || !keys) exit(EXIT_FAILURE);
    memset(keys, 0xff, (padded + 2) * sizeof(*keys));
    memset(bits, 0xff, (padded + 2) * sizeof(*bits));
    uint32_t seed = 41;
    for (size_t p = 0; p < 48; ++p) {
        for (size_t j = 0; j < n; ++j) {
            seed = 1664525u * seed + 1013904223u;
            float x = (seed & 3) ? .75f : 0.f;
            b[p * stride + j] = seed >> 31 ? -x : x;
        }
    }
    int ok = cob_sme_column_signs(b, stride, n, bits + 1) &&
             cob_sme_window_signs(b, stride, n, keys + 1);
    for (size_t j = 0; j < padded; ++j) {
        uint64_t expected = 0;
        for (size_t p = 0; j < n && p < 48; ++p) {
            if (signbit(b[p * stride + j]))
                expected |= UINT64_C(1) << ((p % 4) * 12 + p / 4);
        }
        uint32_t key = 0;
        for (size_t p = 0; j < n && p < 16; ++p)
            if (signbit(b[p * stride + j])) key |= 1u << ((p % 4) * 4 + p / 4);
        if (bits[j + 1] != expected || keys[j + 1] != key) ok = 0;
    }
    if (keys[0] != UINT32_MAX || keys[padded + 1] != UINT32_MAX) ok = 0;
    free(keys);
    if (bits[0] != UINT64_MAX || bits[padded + 1] != UINT64_MAX || !intact(b, 48 * stride)) ok = 0;
    if (!ok) fprintf(stderr, "Sign mismatch at width %zu\n", n);
    free(b - guard);
    free(bits);
    return ok;
}

enum gram_case { GRAM_MIXED, GRAM_BIASED, GRAM_NEAR, GRAM_LATE, GRAM_WITHIN, GRAM_TIES };

/* After a zero prefix, the dot of rows 0 and 1 adds 988 terms just
   below one, then subtracts 988. A long FP32 sum can lose most of
   the residual even though both the prefix and final dot are small. */
static float gram_late_value(int i, int p)
{
    if (i >= 2) {
        int x = i < 64 ? (43 * p + 17) % 509 - 256 : (79 * p + 41) % 503 - 249;
        return p == 1 ? 0.f : x / 4096.f;
    }
    if (p < 384 || (p - 113) % 241 < 8 || (p >= 1214 && p < 1218) || (p >= 2427 && p < 2431))
        return 0.f;
    if (i == 0) return 1.f;
    return p < 1408 ? 1.f - 0x1p-17f : -1.f;
}

/* Cancel within each 512-term block. A test of completed block
   magnitudes alone cannot detect the loss in this residual. */
static float gram_within_value(int i, int p)
{
    if (i >= 2) return gram_late_value(i, p) * .0625f;
    if (p < 512 || p % 8 >= 6) return 0.f;
    int d = p % 4;
    if (i == 0) return 1.f - d * 0x1p-24f;
    return p & 256 ? -1.f + (3 - d) * 0x1p-24f : 1.f - (64 - d) * 0x1p-24f;
}

/* Interrupt both lines at the run samples. The last two rows
   cancel to 62 + 3/1024, but a single FP32 chain gives 62 + 6/1024.
   Checking only the size of the completed dot misses this error. */
static float gram_tie_value(int i, int m, int p)
{
    if (p < 8 || (p >= 113 && p < 121) || (p >= 354 && p < 362) || p >= 506) return 0.f;
    if (i < m - 2) return i >= m / 2 && ((p + 1) / 32) % 2 ? -.0625f : .0625f;
    if (i == m - 2) return 1.f;
    const int t = p + 1 - 8 - 8 * (p >= 121) - 8 * (p >= 362);
    if (t <= 64) return 1.f;
    if (t <= 128) return 1.f - 0x1p-18f;
    if (t <= 256) return 1.f - 0x1p-17f;
    if (t <= 272) return 1.f - 0x1p-16f;
    if (t <= 288) return -1.f + 3 * 0x1p-16f;
    if (t <= 416) return -1.f + 3 * 0x1p-17f;
    if (t <= 480) return -1.f + 3 * 0x1p-18f;
    return -1.f;
}

static int check_gram(int m, int k, enum gram_case kind)
{
    ++cases_run;
    const int compact = kind == GRAM_TIES && m == 129;
    const int lda = compact ? k : k + 3, ldb = compact ? m : m + 5, ldc = compact ? m : m + 7;
    float *a = matrix(m * lda), *b = matrix(k * ldb), *c = matrix(m * ldc);
    uint32_t seed = 17;
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            seed = 1664525u * seed + 1013904223u;
            float u = (seed >> 9) * 0x1p-23f;
            float x = kind == GRAM_BIASED ? .875f + .125f * u : .5f * (u - .5f);
            if (kind == GRAM_LATE) x = gram_late_value(i, p);
            if (kind == GRAM_WITHIN) x = gram_within_value(i, p);
            if (kind == GRAM_TIES) x = gram_tie_value(i, m, p);
            a[i * lda + p] = b[p * ldb + i] = x;
        }
    }
    if (kind == GRAM_NEAR) b[(k / 2 + 3) * ldb + m - 2] += .5f;
    double *ref = calloc((size_t)m * m, sizeof(*ref));
    if (!ref) exit(EXIT_FAILURE);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < m; ++j) ref[i * m + j] += (double)a[i * lda + p] * b[p * ldb + j];

    int ok = 1;
    if (kind == GRAM_NEAR) {
        /* A mismatch in the last partial row group must be found
           before writing either triangle. The public call must use B. */
        const size_t padded = (size_t)(m + 15) / 16 * 16;
        double *sums = aligned_alloc(128, padded * sizeof(*sums));
        if (!sums) exit(EXIT_FAILURE);
        if (cob_sme_gram(m, k, a, lda, b, ldb, c, ldc, sums)) ok = 0;
        free(sums);
        for (int i = 0; i < m * ldc; ++i)
            if (!isnan(c[i])) ok = 0;
    }
    cob_sgemm_rowmajor(m, m, k, a, lda, b, ldb, c, ldc);
    for (int i = 0; i < m && ok; ++i) {
        for (int j = 0; j < m; ++j) {
            if (!(fabs(c[i * ldc + j] - ref[i * m + j]) <= .002)) {
                fprintf(stderr, "Gram at (%d,%d) got %.9g, expected %.9g\n", i, j,
                        c[i * ldc + j], ref[i * m + j]);
                ok = 0;
                break;
            }
        }
        for (int j = m; j < ldc; ++j)
            if (!isnan(c[i * ldc + j])) ok = 0;
    }
    ok &= intact(a, m * lda) && intact(b, k * ldb) && intact(c, m * ldc);
    if (!ok) fprintf(stderr, "Gram case %d failed at M=N=%d, K=%d\n", kind, m, k);
    free(ref);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Exercise both fixed-point formats directly, then call the public
   entry point with a fresh copy of the output. The three possible row
   and column patterns cover the last active lane of every panel. */
static int check_fixed(int m, int n, int k, int group, int pad)
{
    ++cases_run;
    const int lda = k + pad, ldb = n + 3 * pad, ldc = n + 7 * pad;
    const float left = 0x1p-7f, right = 0x1p-6f;
    float *a = matrix(m * lda), *b = matrix(k * ldb), *c = matrix(m * ldc);
    double ref[3][3] = {{0}};
    for (int p = 0; p < k; ++p) {
        const int hi = group == 2 ? 128 : 127;
        const int x[3] = {-128, hi - p % 3, 125 - p % 5};
        const int y[3] = {hi, -128 + p % 5, 120 + p % 4};
        for (int i = 0; i < m; ++i) a[i * lda + p] = left * x[i % 3];
        for (int j = 0; j < n; ++j) b[p * ldb + j] = right * y[j % 3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) ref[i][j] += (double)x[i] * y[j] * left * right;
    }
    int ok = 1;
    for (int direct = 1; direct >= 0; --direct) {
        if (!direct && (m < 128 || n < 128)) break;
        for (int i = 0; i < m * ldc; ++i) c[i] = NAN;
        if (direct)
            ok &= cob_sgemm_sme_fixed(m, n, k, a, lda, b, ldb, c, ldc, group, left, right);
        else
            cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j)
                if (c[i * ldc + j] != (float)ref[i % 3][j % 3]) ok = 0;
            for (int j = n; j < ldc; ++j)
                if (!isnan(c[i * ldc + j])) ok = 0;
        }
    }
    /* No stores are allowed even when the last input element is the
       first mismatch. A rejection must leave the ordinary path usable. */
    for (int i = 0; i < m * ldc; ++i) c[i] = NAN;
    for (int side = 0; side < 2; ++side) {
        float *last = side ? b + (k - 1) * ldb + n - 1 : a + (m - 1) * lda + k - 1;
        const float save = *last;
        const float step = side ? right : left;
        const float bad[] = {step * (group == 4 ? 128 : 129), -129 * step, .5f * step, .1f,
                             -0.f, INFINITY, NAN};
        for (size_t t = 0; t < sizeof(bad) / sizeof(*bad); ++t) {
            *last = bad[t];
            if (cob_sgemm_sme_fixed(m, n, k, a, lda, b, ldb, c, ldc, group, left, right)) ok = 0;
            for (int i = 0; i < m * ldc; ++i)
                if (!isnan(c[i])) ok = 0;
        }
        *last = save;
    }
    if (cob_sgemm_sme_fixed(m, n, k, a, lda, b, ldb, c, ldc, 8, left, right) ||
        cob_sgemm_sme_fixed(m, n, k, a, lda, b, ldb, c, ldc, group, .3f, right))
        ok = 0;
    ok &= intact(a, m * lda) && intact(b, k * ldb) && intact(c, m * ldc);
    if (!ok) fprintf(stderr, "Fixed-point failure at %d x %d x %d, group %d\n", m, n, k, group);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* A short stretch of repeated values in each input can be confined to
   one row and one column. Check the effect on other, unflagged lines
   too, including a different quadrant in a Strassen-sized product. */
static float line_random(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return (float)(*state >> 8) * 0x1p-24f - .5f;
}

static int check_lines(int n, int k, int which)
{
    ++cases_run;
    const int lda = k + 1, ldb = n + 3, ldc = n + 5;
    float *a = matrix(n * lda), *b = matrix(k * ldb), *c = matrix(n * ldc);
    uint32_t state = 772733;
    for (int i = 0; i < n; ++i)
        for (int p = 0; p < k; ++p) a[i * lda + p] = line_random(&state);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[p * ldb + j] = line_random(&state);
    const int h = which == 0 ? n / 2 : 1;
    for (int p = 0; p < k; ++p) {
        if (which == 0) {
            a[p] = 0.f;
            a[h * lda + p] = b[p * ldb + h] = 1.f;
            b[p * ldb] = p >= 64 && p < h ? (p - 63) * 0x1p-26f : 0.f;
        } else if (which == 1 || which == 3) {
            /* The largest dot is outside the two nearly constant lines.
               With the sign reversal even that dot looks small. */
            a[p] = b[p * ldb] = .01f;
            const float xs[4] = {.25f, .5f, 1.f, .125f};
            float x = xs[p & 3];
            a[lda + p] = p < 32 ? 0.f : x;
            b[p * ldb + 1] = p < 32 ? 0.f : (which == 3 && p >= k / 2 ? -x : x - 0x1p-17f / x);
            if (which == 3) {
                for (int i = 2; i < n; ++i)
                    a[i * lda + p] = p >= 32 && p < k / 2 ? (p - 31) / 65536.f : 0.f;
                for (int j = 2; j < n; ++j)
                    b[p * ldb + j] = p >= k / 2 ? (p - k / 2 + 1) / 65536.f : 0.f;
            }
        } else {
            a[p] = 1.f;
            b[p * ldb] = p % 8 < 6 ? 1.f - 0x1p-24f : 1.f;
        }
    }
    cob_sgemm_rowmajor(n, n, k, a, lda, b, ldb, c, ldc);
    int ok = intact(a, n * lda) && intact(b, k * ldb) && intact(c, n * ldc);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!isfinite(c[i * ldc + j])) ok = 0;
            if (i != 0 && i != h && j != 0 && j != h) continue;
            if (i > 3 && j > 3 && (i != h || j != h)) continue;
            double dot = 0.;
            for (int p = 0; p < k; ++p) dot += (double)a[i * lda + p] * b[p * ldb + j];
            if (!(fabs(dot - c[i * ldc + j]) <= .002)) {
                if (ok)
                    fprintf(stderr, "Line check %d at %d,%d got %.9g expected %.12g\n", which, i, j,
                            c[i * ldc + j], dot);
                ok = 0;
            }
        }
        for (int j = n; j < ldc; ++j)
            if (!isnan(c[i * ldc + j])) ok = 0;
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Place opposite runs entirely in the second half of a vector. The
   surrounding products do not share the same sign pattern. */
static int check_windows(int gram)
{
    ++cases_run;
    enum { k = 8192, width = 128 };
    const int m = gram ? width : 33, n = gram ? width : 131;
    const int lda = k + 1, ldb = n + 1, ldc = n + 3;
    float *a = matrix(m * lda), *b = matrix(k * ldb), *c = matrix(m * ldc);
    uint32_t state = 539221;
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[i * lda + p] = line_random(&state);
    for (int p = 0; p < k; ++p) {
        const int run = gram ? 256 : 512;
        const float x = .5f + .5f * (line_random(&state) + .5f);
        const float sign = line_random(&state) < 0.f ? -1.f : 1.f;
        const float y = ((p & run ? -.5f : .5f) - run * 0x1p-27f) / x;
        a[lda + p] = p < k / 2 ? 0.f : sign * x;
        const float rhs = p < k / 2 ? 0.f : sign * y;
        if (gram) a[2 * lda + p] = rhs;
        for (int j = 0; j < n; ++j)
            b[p * ldb + j] = gram ? a[j * lda + p] : (j == 2 ? rhs : line_random(&state));
    }
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    double expected = 0.;
    for (int p = 0; p < k; ++p) expected += (double)a[lda + p] * b[p * ldb + 2];
    int ok = intact(a, m * lda) && intact(b, k * ldb) && intact(c, m * ldc) &&
             fabs(c[ldc + 2] - expected) <= .002 && (!gram || c[ldc + 2] == c[2 * ldc + 1]);
    if (!ok)
        fprintf(stderr, "Window check %d got %.9g expected %.12g\n", gram, c[ldc + 2], expected);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Ask for a prefix of each packed input. Extra rows, columns and
   input padding carry NaNs. Output padding uses a finite sentinel.
   Reuse the same descriptors with both interfaces. */
static int check_reuse(int m, int n, int k, int extra, int padding, int split)
{
    ++cases_run;
    const int height = m + extra, width = n + extra;
    const int lda = k + 3, ldb = width + 2, ldc = n + padding;
    const size_t na = (size_t)height * lda, nb = (size_t)k * ldb, nc = (size_t)m * ldc;
    float *a = matrix(na), *b = matrix(nb), *c = matrix(nc);
    enum { period = 7 };
    double ref[period][period] = {{0}};
    for (int p = 0; p < k; ++p) {
        for (int i = 0; i < m; ++i)
            a[(size_t)i * lda + p] = split ? 1.f : ((i % period + 5 * p) % 17 - 8) * .0625f;
        for (int j = 0; j < n; ++j) {
            /* The exact sum is on the 2^-16 grid throughout. Starting
               a fresh accumulator for the final 512 terms rounds it. */
            float tail = p < 512 ? -.5f : p >= k - 512 ? 1.f - 0x1p-16f : 0.f;
            b[(size_t)p * ldb + j] = split ? tail : ((3 * (j % period) + p) % 13 - 6) * .125f;
        }
        for (int i = 0; i < period; ++i)
            for (int j = 0; j < period; ++j)
                ref[i][j] += (double)a[(size_t)i * lda + p] * b[(size_t)p * ldb + j];
    }
    cob_packed_a_f32 pa = {0};
    cob_packed_b_f32 pb = {0};
    if (cob_sgemm_pack_a(&pa, height, k, a, lda) || cob_sgemm_pack_b(&pb, k, width, b, ldb))
        exit(EXIT_FAILURE);
    float *left = matrix(pa.bytes / sizeof(float)), *right = matrix(pb.bytes / sizeof(float));
    memcpy(left, pa.data, pa.bytes);
    memcpy(right, pb.data, pb.bytes);
    int ok = 1;
    for (int both = 0; both <= 1 && ok; ++both) {
        for (size_t i = 0; i < nc; ++i) c[i] = -98765.f;
        if (both)
            cob_sgemm_rowmajor_packed_ab(m, n, k, &pa, &pb, c, ldc);
        else
            cob_sgemm_rowmajor_packed_b(m, n, k, a, lda, &pb, c, ldc);
        ok = intact(a, na) && intact(b, nb) && intact(c, nc) && !memcmp(pa.data, left, pa.bytes) &&
             !memcmp(pb.data, right, pb.bytes);
        for (int i = 0; i < m && ok; ++i) {
            for (int j = 0; j < n; ++j)
                if (c[(size_t)i * ldc + j] != ref[i % period][j % period]) ok = 0;
            for (int j = n; j < ldc; ++j)
                if (c[(size_t)i * ldc + j] != -98765.f) ok = 0;
        }
        if (!ok)
            fprintf(stderr, "Packed %s failed %d x %d x %d prefix %d\n", both ? "AB" : "B", m, n, k,
                    extra);
    }
    if (!extra && pa.mr == 32 && pb.nr == 32) {
        /* A truncated last panel must never go through a fallback. */
        for (size_t t = 0; t < nc; ++t) c[t] = -98765.f;
        --pa.bytes;
        cob_sgemm_rowmajor_packed_ab(m, n, k, &pa, &pb, c, ldc);
        ++pa.bytes;
        --pb.bytes;
        cob_sgemm_rowmajor_packed_b(m, n, k, a, lda, &pb, c, ldc);
        cob_sgemm_rowmajor_packed_ab(m, n, k, &pa, &pb, c, ldc);
        ++pb.bytes;
        for (size_t t = 0; t < nc; ++t)
            if (c[t] != -98765.f) ok = 0;
    }
    cob_sgemm_free_packed_a(&pa);
    cob_sgemm_free_packed_b(&pb);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    free(left - guard);
    free(right - guard);
    return ok;
}

/* The last vector overlaps the previous one. Multiplying a repeated
   infinity by a masked zero would turn a valid infinite dot into NaN. */
static int check_overlap(int k, int stride)
{
    ++cases_run;
    float a[9 * 7], b[2 * 7], c[9 * 2];
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < k; ++j) a[i * k + j] = j == 3 ? INFINITY : 1.f;
        c[i * stride] = 0.f;
        if (stride == 2) c[i * stride + 1] = -1.f;
    }
    for (int j = 0; j < k; ++j) {
        b[j * stride] = 1.f;
        if (stride == 2) b[j * stride + 1] = NAN;
    }
    cob_sgemm_rowmajor(9, 1, k, a, k, b, stride, c, stride);
    for (int i = 0; i < 9; ++i)
        if (c[i * stride] != INFINITY || (stride == 2 && c[i * stride + 1] != -1.f)) {
            fprintf(stderr, "overlap at K=%d, stride=%d, row=%d\n", k, stride, i);
            return 0;
        }
    return 1;
}

/* Increments just below a rounding boundary can reinforce the same
   error for an entire group, even when the two banks alternate. */
static int check_banks(int m, int n)
{
    ++cases_run;
    enum { k = 512 };
    float a[5 * k];
    float *b = malloc((size_t)k * n * sizeof(float)), *c = malloc((size_t)m * n * sizeof(float));
    if (!b || !c) {
        free(b);
        free(c);
        return 0;
    }
    double target = 0.;
    for (int p = 0; p < k; p++) {
        const int t = (n <= 512 ? p / 2 : p % 256) + 1;
        int scale = 1;
        while (32 * scale <= 15 * t) scale *= 2;
        for (int i = 0; i < m; ++i) a[i * k + p] = 1.f - ((p & 7) + 1) * 0x1p-7f;
        const float initial = m > 1 && p >= 256 ? -63.f / 64.f : 1.f;
        b[p * n] = initial - (t <= 2 ? 0.f : scale * 0x1p-24f);
        for (int j = 1; j < n; ++j) b[p * n + j] = ((p / 32) & 1 ? -1.f : 1.f) * (p + 1) / k;
        target += (double)a[p] * b[p * n];
    }
    cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
    const int ok = fabs(c[0] - target) <= .002;
    if (!ok) fprintf(stderr, "%dx%d rows, got %.10f, expected %.10f\n", m, n, c[0], target);
    free(b);
    free(c);
    return ok;
}

/* Ordinary terms interrupt runs of products
   just below an FP32 rounding boundary. Neither operand is constant.
   Hide the pair outside the sampled grid, including a partial chunk
   of the row index and padded rows. */
static float sample_unit(uint32_t *state)
{
    *state = 1664525u * *state + 1013904223u;
    return (float)(*state >> 8) * 0x1p-24f;
}

enum gap { NO_GAP, LONG_GAP, PERIODIC_GAPS };

static int check_reciprocal(int m, int n, int k, int pad, enum gap gaps)
{
    ++cases_run;
    const int row = m - 1, col = n - 1;
    const int lda = k + pad, ldb = n + 2 * pad, ldc = n + 3 * pad;
    float *a = matrix((size_t)m * lda);
    float *b = matrix((size_t)k * ldb);
    float *c = matrix((size_t)m * ldc);
    uint32_t state = 726517;
    const int periodic = gaps == PERIODIC_GAPS;
    const float scale = periodic ? .25f : 1.f;
    const float level = periodic ? .625f : .875f;
    const float step = periodic ? 0x1p-17f : 0x1p-16f;
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[i * lda + p] = (sample_unit(&state) - .5f) * scale;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[p * ldb + j] = (sample_unit(&state) - .5f) * scale;
    double target = 0.;
    for (int p = 0; p < k; ++p) {
        const int paused =
            periodic ? p % 4 == 0 : gaps == LONG_GAP && p >= k / 2 + 12 && p < 3 * k / 4 + 16;
        if (p >= k / 8 && !paused) {
            const float x = level + (1.f - level) * sample_unit(&state);
            const float sign = p % 37 == 0 ? -1.f : 1.f;
            a[row * lda + p] = sign * x;
            b[p * ldb + col] = sign * (level - step) / x;
        }
        target += (double)a[row * lda + p] * b[p * ldb + col];
    }
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    int ok = fabs(c[row * ldc + col] - target) <= .002 &&
             intact(a, (size_t)m * lda) && intact(b, (size_t)k * ldb) && intact(c, (size_t)m * ldc);
    for (int i = 0; i < m; ++i)
        for (int j = n; j < ldc; ++j) ok &= isnan(c[i * ldc + j]);
    if (!ok)
        fprintf(stderr, "%dx%dx%d reciprocal, got %.10f, expected %.10f\n", m, n, k,
                c[row * ldc + col], target);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Correlated signs remain useful when gaps in both later windows
   interrupt a long run. Neither line has to be constant. */
static int check_sign_gaps(int vary, int start, int end, int width)
{
    ++cases_run;
    enum { m = 32, n = 63, k = 752 };
    float *a = matrix(m * k), *b = matrix(k * n), *c = matrix(m * n);
    double target = 0.;
    for (int p = 0; p < k; ++p) {
        const float sign = p % 2 ? -1.f : 1.f;
        const float weight =
            (p >= start && p < start + width) || (p >= end && p < end + width) ? .25f : 1.f;
        for (int i = 0; i < m; ++i) a[i * k + p] = sign * (1.f - (p % 8 + 1) / 64.f);
        b[p * n] = sign * (1.f - (vary ? (p % 4) / 16.f : 0.f) - 0x1p-16f) * weight;
        const float background = vary ? (p % 8 + 1) / 32.f : 1.f / 64 + p / 2048.f;
        for (int j = 1; j < n; ++j) b[p * n + j] = sign * ((p / 47) % 2 ? -background : background);
        target += (double)a[p] * b[p * n];
    }
    cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
    int ok = 1;
    for (int i = 0; i < m; ++i) ok &= fabs(c[i * n] - target) <= .002;
    if (!ok) fprintf(stderr, "Sign gaps %d, got %.10f, expected %.10f\n", vary, c[0], target);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* Make positive and negative banks nearly cancel in an unsampled
   column. Leave gaps across the short run checks, including the
   middle of the dot. A 512-term piece is part of a longer product. */
static int check_alternating(int n, int k)
{
    ++cases_run;
    enum { m = 2 };
    float *a = matrix((size_t)m * k);
    float *b = matrix((size_t)k * n);
    float *c = matrix((size_t)m * n);
    int active = 0;
    double ref = 0.;
    for (int p = 0; p < k; p += 4) {
        if (p % 512 == 0) active = 0;
        int skip = p < 32 || p >= k - 8;
        for (int t = p; t < p + 4; ++t)
            if (t >= 113 && (t - 113) % 241 < 8) skip = 1;
        for (int q = 1; q <= 3; ++q)
            if (p >= q * k / 4 - 4 && p < q * k / 4 + 8) skip = 1;
        for (int t = p; t < p + 4; ++t) {
            const float sign = t & 1 ? -1.f : 1.f;
            const float x = skip ? 0.f : 1.f;
            for (int i = 0; i < m; ++i) a[i * k + t] = x;
            const float delta = active >= 64 && !(t & 1) ? 0x1p-18f : 0.f;
            b[t * n] = x * (sign - delta);
            for (int j = 1; j < n; ++j) b[t * n + j] = x * sign * (1 + t % 509) / 2048.f;
            ref += (double)x * b[t * n];
        }
        active += !skip;
    }
    cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
    const int ok = fabs(c[0] - ref) <= .002 && fabs(c[n] - ref) <= .002;
    if (!ok) fprintf(stderr, "alternating %dx%dx%d, got %.10f, expected %.10f\n", m, n, k, c[0], ref);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* A large cancelling pair can lose the small increments between
   banks. Alternating very large values can overflow separate sums. */
static int check_scale(int m, int n, int k, int pad, int spike, int left)
{
    ++cases_run;
    const int lda = k + pad, ldb = n + 2 * pad, ldc = n + 3 * pad;
    float *a = matrix((size_t)m * lda);
    float *b = matrix((size_t)k * ldb);
    float *c = matrix((size_t)m * ldc);
    for (int p = 0; p < k; ++p) {
        float y = 1.f / 256;
        if (spike < 0)
            y = p & 1 ? -0x1p125f : 0x1p125f;
        else if (p == spike || p == spike + 2)
            y = p == spike ? 65536.f : -65536.f;
        for (int i = 0; i < m; ++i) a[i * lda + p] = left ? y : 1.f;
        for (int j = 0; j < n; ++j) b[p * ldb + j] = left ? 1.f : y;
    }
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    const float ref = spike < 0 ? 0.f : (k - 2) / 256.f;
    int ok = intact(a, (size_t)m * lda) && intact(b, (size_t)k * ldb) && intact(c, (size_t)m * ldc);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) ok &= c[i * ldc + j] == ref;
        for (int j = n; j < ldc; ++j) ok &= isnan(c[i * ldc + j]);
    }
    if (!ok)
        fprintf(stderr, "scale %dx%dx%d pad=%d spike=%d left=%d, got %.10f, expected %.10f\n",
                m, n, k, pad, spike, left, c[0], ref);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

int main(void)
{
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2p1", &sme, &size, NULL, 0) || !sme) {
        puts("Skipping Apple pipeline tests on a CPU without SME2.1");
        return EXIT_SUCCESS;
    }
    if (!check_sign_gaps(0, 376, 564, 17) || !check_sign_gaps(1, 376, 564, 17) ||
        !check_sign_gaps(1, 264, 550, 56))
        return EXIT_FAILURE;
    const struct {
        int m, n, k, pad;
        enum gap gaps;
    } reciprocal[] = {
        /* Each short row count, including the last lane of a
           four-column group that overlaps the previous group. */
        {1, 4, 2197, 1, NO_GAP},
        {2, 5, 2197, 3, LONG_GAP},
        {3, 63, 2247, 1, PERIODIC_GAPS},
        {4, 257, 2304, 2, NO_GAP},
        {4, 519, 4097, 0, LONG_GAP},
        {17, 63, 875, 0, NO_GAP},
        {17, 63, 1319, 0, LONG_GAP},
        {17, 63, 1152, 0, PERIODIC_GAPS},
        {45, 40, 1280, 3, PERIODIC_GAPS},
        {1027, 19, 1984, 1, NO_GAP},
        /* A mixed initial sample can still require a wide sum after
           the ordinary product, even with gaps and padded rows. */
        {128, 191, 1535, 0, NO_GAP},
        {513, 384, 1535, 1, LONG_GAP},
        {513, 384, 1535, 1, PERIODIC_GAPS},
        /* Local and extended indices, saved column keys, the last slot
           of a full chunk and a short final chunk. */
        {256, 317, 1947, 3, NO_GAP},
        {257, 191, 1947, 0, NO_GAP},
        {1024, 256, 1984, 1, NO_GAP},
        {1025, 318, 1984, 0, LONG_GAP},
        {1027, 319, 1910, 5, PERIODIC_GAPS},
    };
    const size_t probes = sizeof(reciprocal) / sizeof(*reciprocal);
    for (size_t t = 0; t < probes; ++t)
        if (!check_reciprocal(reciprocal[t].m, reciprocal[t].n, reciprocal[t].k, reciprocal[t].pad,
                              reciprocal[t].gaps))
            return EXIT_FAILURE;
    if (!check_banks(1, 512) || !check_banks(1, 513) || !check_banks(5, 6145))
        return EXIT_FAILURE;
    const int boundaries[] = {1087, 1088, 1089, 1920, 2047, 2048, 2049};
    const size_t reductions = sizeof(boundaries) / sizeof(*boundaries);
    for (size_t t = 0; t < reductions; ++t)
        for (int n = 2; n <= 4; ++n)
            if (!check(33 + (int)t, n, boundaries[t], 0, HALFWAY)) return EXIT_FAILURE;
    for (int k = 3072; k <= 8192; k += 1024)
        if (!check_alternating(17, k) || !check_alternating(33, k)) return EXIT_FAILURE;
    /* The vector strip uses four banks. Vary all remainders and
       cross each transition with compact and independent strides. */
    const int strips[] = {408, 832, 1408, 1952, 3200};
    for (size_t t = 0; t < sizeof(strips) / sizeof(*strips); ++t)
        for (int extra = -1; extra <= 1; ++extra) {
            const int k = strips[t] + extra;
            if (!check(2, 17, k, 0, MIXED) || !check(3, 33, k, 1, HALF_ROW) ||
                !check(4, 64, k, 0, HALFWAY) || !check(4, 47, k, 1, MIXED))
                return EXIT_FAILURE;
        }
    for (int n = 16; n <= 65; ++n) {
        if (!check(2, n, 1952 - n % 4, n % 2, MIXED) ||
            !check(3, n, 3200 - n % 4, 1 - n % 2, MIXED) ||
            !check(4, n, 3200 - n % 4, n % 2, HALF_ROW))
            return EXIT_FAILURE;
    }
    for (int pad = 0; pad <= 1; ++pad) {
        if (!check_scale(3, 33, 302, pad, 112, 1) || !check_scale(128, 64, 302, pad, 136, 0))
            return EXIT_FAILURE;
        for (int m = 1; m <= 4; ++m) {
            if (!check_scale(m, m == 1 ? 5 : 33, 512, pad, 0, 0) ||
                !check_scale(m, m <= 2 ? 17 : 48, 512, pad, 112, 0) ||
                !check_scale(m, 64, 512, pad, -1, 0) || !check_scale(m, 63, 512, pad, 112, 1))
                return EXIT_FAILURE;
        }
    }
    /* Stress the last slab on both sides of each cap. Include the
       odd and even banks and partial 64-column groups. */
    const int slabs[] = {512, 752, 768, 848, 928, 1184, 1408, 1536, 1600, 2048};
    for (size_t t = 0; t < sizeof(slabs) / sizeof(*slabs); t++) {
        for (int extra = 0; extra <= 1; extra++) {
            const int k = slabs[t] + extra;
            if (!check(5, 65, k, extra, HALFWAY) || !check(16, 129, k, 1 - extra, HALF_ROW))
                return EXIT_FAILURE;
            if (k >= 1536 && (!check(1, 257, k, extra, HALF_ROW) ||
                              !check(1, 575, k, 1 - extra, HALF_ROW) ||
                              !check(4, 511, k, extra, HALF_ROW)))
                return EXIT_FAILURE;
        }
    }
    /* Both candidate depths for a nonuniform row. A dense final
       row can exceed the budget after many small rows have passed. */
    const int varying[] = {1185, 1359, 1360, 1361, 1537, 1664, 1665, 2049,
                           2351, 2352, 2353, 2751, 2752, 2753};
    for (size_t t = 0; t < sizeof(varying) / sizeof(*varying); ++t) {
        const int k = varying[t];
        if (!check(1, 1031, k, 1, MIXED) || !check(3, 127, k, 0, MIXED) ||
            !check(13, 513, k, 1, MIXED) || !check_reciprocal(7, 512, k, t % 2, LONG_GAP))
            return EXIT_FAILURE;
    }
    /* Transpose A during the first tile. Exercise partial input rows,
       output strips, depth tails and the last 16 positions of the buffer. */
    for (int i = 0; i < 16; ++i) {
        if (!check(8 + i % 9, 65 + i, 497 + i, i % 2, MIXED) ||
            !check(8 + i % 9, 512 - i, 1024 + i, 1, HALF_ROW))
            return EXIT_FAILURE;
    }
    if (!check(7, 65, 513, 0, MIXED) || !check(8, 64, 513, 1, MIXED) ||
        !check(16, 513, 511, 0, MIXED))
        return EXIT_FAILURE;
    /* Finish the last one, two or three bands, with depth tails of
       all four lengths and both overwrites and additions to C. */
    const int edges[] = {1, 15, 16, 17, 31, 32, 33, 47, 48, 49};
    for (size_t t = 0; t < sizeof(edges) / sizeof(*edges); ++t) {
        for (int extra = 0; extra < 4; ++extra) {
            if (!check(5, 64 + edges[t], 192 + extra, extra & 1, MIXED) ||
                !check(11, 128 + edges[t], 512 + extra, (extra + 1) & 1, HALFWAY) ||
                !check(16, 512 + edges[t], 1024 + extra, extra & 1, HALF_ROW))
                return EXIT_FAILURE;
        }
    }
    /* Direct reads of compact B around the panel capacity limits. */
    if (!check(17, 512, 193, 0, MIXED) || !check(170, 512, 768, 0, MIXED) ||
        !check(171, 512, 768, 0, MIXED) || !check(256, 1024, 767, 0, MIXED) ||
        !check(64, 2048, 768, 0, MIXED) || !check(65, 2048, 768, 0, MIXED) ||
        !check(129, 1536, 682, 0, MIXED) || !check(129, 1536, 683, 0, MIXED))
        return EXIT_FAILURE;
    /* A compact stride can meet a cache boundary partway through
       a panel. Include both ends of the packed range and its neighbors. */
    if (!check(383, 511, 384, 0, MIXED) || !check(384, 510, 384, 0, MIXED) ||
        !check(385, 513, 383, 0, MIXED) || !check(385, 513, 385, 0, MIXED) ||
        !check(399, 514, 768, 0, MIXED) || !check(400, 515, 768, 0, MIXED) ||
        !check(401, 1023, 511, 0, MIXED) || !check(402, 1025, 512, 1, MIXED) ||
        !check(403, 1537, 385, 0, MIXED) || !check(404, 2050, 389, 0, MIXED))
        return EXIT_FAILURE;
    if (!check_edge_ties(384, 513, STRIP_TIE) || !check_edge_ties(400, 514, STRIP_TIE) ||
        !check_edge_ties(385, 510, BOTTOM_TIE) || !check_edge_ties(386, 1023, BOTTOM_TIE) ||
        !check_edge_ties(387, 1535, BOTTOM_TIE) || !check_edge_ties(385, 2049, STRIP_TIE) ||
        !check_edge_ties(384, 511, INTERIOR_TIE) || !check_edge_ties(96, 512, INTERIOR_TIE) ||
        !check_edge_ties(119, 510, INTERIOR_TIE))
        return EXIT_FAILURE;
    /* Cross each split of the compact dot kernels, including the
       last full slab and its first incomplete successor. */
    const int short_dots[] = {301, 302, 1088, 1089, 2048, 2049, 3072, 3073, 3584, 3585, 4096,
                              4097, 4608, 4609, 6144, 6145, 7296, 7297, 9728, 9729, 12544, 12545};
    const size_t narrow = sizeof(short_dots) / sizeof(*short_dots);
    for (size_t t = 0; t < narrow; ++t) {
        const int rows = 1 + (int)(t % 16);
        for (int n = 2; n <= 4; ++n) {
            if (!check(rows, n, short_dots[t], 0, HALFWAY) ||
                !check(17 - rows, n, short_dots[t], 0, HALF_VECTOR))
                return EXIT_FAILURE;
        }
    }
    if (!check(1, 4, 7296, 0, HALFWAY) || !check(4, 3, 7295, 0, HALFWAY) ||
        !check(16, 4, 12544, 0, HALF_VECTOR))
        return EXIT_FAILURE;
    /* Direct FP64 sums include one to four rows per block, short
       final vectors, and the transition back to the general path. */
    const int deep_dots[] = {6145, 7297, 8193, 12545, 16383, 16384, 16385, 65535, 65536};
    for (size_t t = 0; t < sizeof(deep_dots) / sizeof(*deep_dots); ++t) {
        for (int n = 1; n <= 4; ++n) {
            if (!check(1, n, deep_dots[t], 0, HALFWAY) ||
                !check(3, n, deep_dots[t], 0, MIXED) ||
                !check(n == 2 ? 8 : 4, n, deep_dots[t], 0, MIXED))
                return EXIT_FAILURE;
        }
    }
    if (!check(9, 2, 12545, 0, MIXED) || !check(5, 3, 16385, 0, HALFWAY) ||
        !check(4, 4, 65537, 0, MIXED))
        return EXIT_FAILURE;
    const int long_dots[] = {4095, 4096, 4097, 5123, 5632, 5633, 7936, 7937, 8192, 8193};
    const size_t vectors = sizeof(long_dots) / sizeof(*long_dots);
    for (size_t t = 0; t < vectors; ++t) {
        if (!check(15 + (int)t, 1, long_dots[t], 0, HALFWAY) ||
            !check(9 + (int)t, 1, long_dots[t], 0, HALF_VECTOR) ||
            !check(769 + (int)t, 1, long_dots[t], 0, BIASED))
            return EXIT_FAILURE;
    }
    for (int k = 5; k <= 7; ++k)
        if (!check_overlap(k, 1) || !check_overlap(k, 2)) return EXIT_FAILURE;
    const size_t widths[] = {1, 7, 15, 16, 17, 63, 64, 65, 127, 513, 1023, 1024};
    const size_t sign_cases = sizeof(widths) / sizeof(*widths);
    for (size_t i = 0; i < sign_cases; ++i)
        if (!check_signs(widths[i]) || !check_mass(widths[i])) return EXIT_FAILURE;
    if (!check_reuse(16, 23, 17, 0, 0, 0) || !check_reuse(31, 32, 33, 5, 1, 0) ||
        !check_reuse(32, 31, 32, 31, 1, 0) || !check_reuse(37, 124, 150, 6, 7, 0) ||
        !check_reuse(65, 67, 4095, 17, 7, 0) || !check_reuse(127, 131, 4096, 1, 0, 0) ||
        !check_reuse(128, 69, 4097, 0, 7, 0) || !check_reuse(129, 99, 4608, 45, 0, 1) ||
        !check_reuse(513, 128, 4608, 0, 0, 1) || !check_reuse(256, 257, 8193, 0, 0, 0) ||
        !check_reuse(151, 119, 4099, 12, 17, 0))
        return EXIT_FAILURE;
    if (!check_lines(2560, 2560, 0) || !check_lines(128, 1536, 1) ||
        !check_lines(128, 65536, 2) || !check_lines(128, 1536, 3) ||
        !check_windows(0) || !check_windows(1))
        return EXIT_FAILURE;
    if (!check_gram(131, 1031, GRAM_MIXED) || !check_gram(257, 513, GRAM_BIASED) ||
        !check_gram(131, 1031, GRAM_NEAR) || !check_gram(128, 2432, GRAM_LATE) ||
        !check_gram(128, 8192, GRAM_WITHIN) || !check_gram(129, 511, GRAM_TIES) ||
        !check_gram(192, 511, GRAM_TIES) || !check_gram(257, 511, GRAM_TIES))
        return EXIT_FAILURE;
    for (int group = 2; group <= 4; group += 2) {
        const char *key = group == 4 ? "hw.optional.arm.SME_I8I32" : "hw.optional.arm.SME_I16I32";
        size = sizeof(sme);
        if (sysctlbyname(key, &sme, &size, NULL, 0) || !sme) continue;
        if (!check_fixed(129, 193, 1025, group, 1) || !check_fixed(128, 128, 1536, group, 0) ||
            !check_fixed(17, 19, 65536, group, 1))
            return EXIT_FAILURE;
    }
    if (!check(16, 64, 301, 0, HALFWAY) || !check(16, 64, 302, 0, HALFWAY) ||
        !check(17, 65, 319, 1, HALFWAY) || !check(33, 1, 448, 0, HALFWAY) ||
        !check(33, 1, 1024, 1, HALFWAY))
        return EXIT_FAILURE;
    if (!check_isolated_row() || !check_cancellation()) return EXIT_FAILURE;
    for (int kind = 0; kind < 3; ++kind)
        if (!check_periodic_column(kind)) return EXIT_FAILURE;
    if (!check_outlier(32, 4337, 35, 23, 0, 1) || !check_outlier(3, 11043, 66, 2, 0, 1) ||
        !check_outlier(141, 2679, 0, 0, 0, 1)) return EXIT_FAILURE;
    for (int pad = 0; pad <= 1; ++pad)
        if (!check_outlier(32, 4337, 35, 23, 1, pad) ||
            !check_outlier(40, 2048, 35, 23, 2, pad)) return EXIT_FAILURE;
    if (!check_outlier(131, 302, 35, 130, 3, 0) || !check_outlier(131, 320, 35, 130, 3, 0) ||
        !check_outlier(131, 357, 35, 130, 3, 0) || !check_outlier(40, 4093, 0, 0, 4, 1))
        return EXIT_FAILURE;
    for (int pad = 0; pad <= 1; ++pad)
        if (!check_outlier(48, 1536, 0, 0, 5, pad) ||
            !check_outlier(1024, 2048, 0, 0, 6, pad))
            return EXIT_FAILURE;
    /* Crossing 512 columns leaves no second set of accumulators for
       the odd terms. A single 512-term chain loses more than 0.002. */
    if (!check(1, 512, 512, 0, LATE) || !check(1, 513, 512, 0, LATE) ||
        !check(1, 1024, 512, 1, LATE) || !check(1, 1025, 512, 0, LATE))
        return EXIT_FAILURE;
    const int cases[][3] = {
        /* Long strips of shallow products, with and without padding. */
        {147, 1, 1},        {127, 1, 2},        {252, 1, 3},        {93, 1, 7},
        {89, 1, 36},        {513, 1, 61},       {2049, 1, 64},      {4095, 1, 127},
        {65536, 2, 5},      {65537, 3, 5},      {153, 4, 9},        {255, 7, 11},
        {1027, 6, 12},      {1543, 9, 13},      {413, 11, 16},      {619, 12, 8},
        {132, 15, 7},       {511, 16, 5},       {103, 2, 29},       {257, 3, 31},
        {733, 4, 32},       {121, 5, 17},       {219, 6, 23},       {333, 8, 24},
        /* A partial group of four rows can fall in either half of ZA. */
        {22, 2, 33},        {47, 2, 64},        {65, 2, 101},       {95, 2, 139},
        {147, 3, 64},       {131, 3, 191},      {99, 3, 229},       {377, 3, 312},
        {51, 4, 67},        {85, 4, 87},        {121, 4, 192},       {527, 4, 321},
        {113, 2, 1087},     {573, 3, 1088},     {215, 4, 1088},     {217, 4, 1089},
        /* Live and next panels cross page and cache boundaries. */
        {5, 1023, 3584},    {6, 1024, 4097},    {7, 2048, 1887},    {8, 192, 16433},
        {9, 2031, 1795},    {11, 4177, 1123},   {13, 4096, 1249},   {16, 1537, 2399},
        {8, 8, 4},         {8, 8, 64},        {8, 16, 24},       {8, 32, 16},
        {16, 8, 32},       {16, 16, 12},      {16, 16, 17},      {16, 16, 20},
        {24, 8, 20},       {24, 16, 8},       {32, 32, 4},       {32, 32, 8},
        {2, 2, 9},         {2, 16, 16},       {3, 32, 48},       {4, 33, 47},
        {5, 47, 42},       {9, 15, 13},       {15, 48, 48},      {16, 2, 47},
        {17, 16, 48},      {32, 9, 41},       {33, 13, 14},      {48, 16, 47},
        {3, 15, 1363},     {4, 64, 4095},     {9, 31, 513},      {16, 63, 512},
        {16, 16, 16},      {16, 80, 48},      {32, 96, 32},      {47, 48, 47},
        {48, 32, 64},      {64, 16, 128},     {80, 80, 80},      {96, 96, 96},
        {112, 208, 112},   {160, 192, 32},    {224, 112, 16},    {256, 464, 128},
        {17, 3135, 187},   {31, 3487, 307},   {32, 3904, 368},   {30, 4096, 369},
        {22, 5119, 306},   {24, 5121, 299},   {29, 3005, 523},   {32, 3005, 524},
        {255, 689, 769},   {256, 689, 768},   {256, 689, 769},    {257, 1026, 689},
        {544, 523, 1802},  {350, 738, 788},   {271, 2303, 1152},  {273, 2305, 1153},
        {97, 4096, 16},    {256, 2048, 64},   {385, 4095, 173},   {144, 3072, 192},
        {1024, 1536, 86},  {73, 4097, 193},   {277, 1535, 127},   {144, 3071, 15},
        {512, 2048, 512},  {1024, 1024, 1024}, {1025, 1473, 1539}, {768, 3136, 1665},
        {369, 896, 1321},  {512, 801, 1479},   {512, 481, 1913},   {445, 1055, 2115},
        {515, 1025, 2333}, {641, 1040, 2047},  {190, 545, 889},    {208, 1041, 2476},
        {1, 1, 64},        {2, 1, 69},         {4, 1, 79},        {7, 1, 127},
        {8, 1, 129},       {12, 1, 301},       {15, 1, 1537},     {16, 1, 513},
        {31, 1, 63},       {32, 1, 255},       {256, 1, 129},     {255, 1, 4099},
        {513, 3072, 128},  {577, 3363, 137},   {623, 3451, 579},  {840, 3486, 1053},
        {41, 33, 2047},    {48, 47, 2048},     {64, 48, 2049},    {79, 49, 1031},
        {89, 63, 512},     {47, 64, 3073},     {34, 65, 1026},    {76, 80, 2049},
        {65, 81, 1027},    {87, 96, 129},      {113, 97, 1025},   {99, 112, 1741},
        {180, 193, 2213},  {51, 273, 512},     {117, 1295, 556},  {180, 1400, 1104},
        {1, 63, 3},        {1, 64, 15},        {1, 65, 256},      {1, 127, 257},
        {1, 129, 511},     {1, 191, 512},      {1, 192, 513},     {1, 193, 5},
        {1, 255, 39},      {1, 256, 511},      {1, 257, 1024},    {1, 355, 4101},
        {1, 479, 257},     {5, 65, 2059},      {7, 4095, 1025},   {16, 1047, 4097},
        {1, 2, 1},         {1, 15, 3},         {1, 17, 4},        {2, 2, 7},
        {3, 127, 7},       {4, 257, 4},        {4, 33, 127},      {5, 2, 128},
        {5, 17, 77},       {6, 4096, 128},     {7, 15, 257},      {8, 31, 9},
        {12, 32, 1},       {16, 7, 33},        {16, 65, 215},     {17, 2, 1},
        {31, 3, 7},        {32, 7, 16},        {33, 16, 15},      {99, 15, 2047},
        {103, 16, 2048},   {37, 11, 2051},     {32, 17, 17},      {33, 18, 8},
        {97, 23, 1023},    {127, 31, 1024},    {128, 32, 1029},   {41, 33, 1},
        {209, 191, 3},     {128, 1024, 7},     {1024, 576, 1536}, {513, 1089, 769},
        {512, 513, 1536},  {1025, 2049, 1024}, {512, 639, 768},   {497, 640, 1025},
        {17, 16, 8},       {17, 33, 23},       {31, 64, 15},      {32, 65, 16},
        {33, 16, 513},     {47, 47, 48},       {48, 48, 48},      {49, 47, 45},
        {81, 93, 82},      {137, 193, 92},     {97, 97, 97},      {51, 255, 255},
        {52, 1024, 511},   {48, 513, 31},      {32, 1024, 513},   {67, 1024, 511},
        {191, 2048, 33},   {320, 1153, 512},   {321, 1793, 513},  {321, 2049, 513},
        {320, 1024, 1024}, {320, 1025, 2049},  {513, 2112, 513},  {320, 4097, 287},
        {576, 1088, 2048}, {129, 385, 576},    {16, 257, 65},     {17, 256, 64},
        {31, 257, 511},    {32, 2048, 512},    {33, 577, 255},    {48, 513, 257},
        {49, 769, 513},    {63, 512, 1024},    {64, 255, 256},    {64, 513, 1025},
        {65, 641, 127},    {112, 256, 1025},   {113, 512, 129},   {128, 2112, 2049},
        {255, 511, 65},    {256, 128, 128},    {256, 255, 513},   {256, 256, 256},
        {256, 512, 512},   {257, 513, 1023},   {257, 514, 1024},  {320, 257, 159},
        {511, 1025, 65},   {512, 1024, 127},   {513, 577, 161},   {576, 513, 137},
        {640, 1024, 256},  {320, 768, 2049},   {321, 129, 4097},  {256, 256, 4096},
        {273, 513, 2079},  {512, 512, 512},
        /* Compact and padded matrix products straddling a full ZA tile. */
        {32, 32, 16},       {32, 32, 17},       {32, 32, 23},       {32, 32, 28},
        {32, 32, 32},       {32, 32, 33},       {32, 32, 47},       {32, 32, 48},
        /* Overlap the last complete rows or columns without reading padding. */
        {4, 4, 1},          {5, 6, 9},          {6, 13, 6},         {9, 11, 7},
        {4, 7, 33},         {10, 7, 12},        {13, 4, 28},        {13, 15, 3},
        {15, 17, 5},        {16, 46, 1},        {31, 33, 2},        {7, 59, 3},
        /* One to three rows below a whole direct panel. */
        {17, 127, 383},     {18, 128, 767},     {19, 449, 769},     {20, 511, 171},
        {17, 1117, 219},    {33, 241, 391},     {34, 435, 201},     {35, 1771, 1075},
        {49, 1127, 1031},   {50, 2019, 1152},   {51, 253, 1153},    {67, 453, 601},
        {17, 1, 1537},      {33, 1, 2816},      {64, 1, 3072},      {171, 1, 3073},
        {14, 1, 4009},      {16, 1, 4095},      {32, 1, 4096},      {35, 1, 4097},
        /* Alternating A slabs, pending B groups, short and masked tails. */
        {49, 257, 3072},    {63, 320, 4097},    {65, 319, 3501},    {72, 449, 4096},
        {96, 641, 3281},    {112, 448, 4547},   {123, 353, 5196},   {144, 1472, 4001},
        {192, 2112, 3072},  {223, 729, 3145},   {224, 2047, 5135},  {225, 2240, 3986},
        {33, 2305, 192},    {42, 2817, 265},    {48, 2580, 2048},   {49, 4095, 2231},
        {59, 2306, 2161},   {63, 4096, 513},    {67, 2880, 3301},   {97, 3329, 2127},
        {128, 1280, 2061},  {191, 1024, 2115},  {333, 1001, 4101},  {512, 2048, 3075},
        /* A shared vector across four rows, varying the runtime pitch. */
        {16, 1, 65},        {16, 1, 192},       {47, 1, 255},       {48, 1, 257},
        {64, 1, 511},       {32, 1, 1024},      {96, 1, 1281},      {33, 1, 2047},
        {129, 1, 4095},     {1024, 1, 4097},    {19, 2, 191},       {20, 2, 192},
        {31, 2, 193},       {49, 3, 259},       {48, 4, 383},       {65, 4, 384},
        {151, 2, 4094},     {131, 3, 4099},     {521, 4, 4333},     {643, 2, 8371},
        {5, 3913, 1253},    {6, 3507, 1501},    {7, 4097, 1641},    {8, 2361, 2543},
        /* Two and one ZA tiles per sixteen rows, with masked final loads,
           near-conflicting row strides and a trailing group of rows. */
        {32, 1, 128},       {64, 1, 192},       {96, 1, 512},       {128, 1, 1024},
        {96, 1, 1088},      {64, 1, 1089},      {128, 1, 1152},     {64, 1, 1216},
        {63, 1, 1408},      {65, 1, 1472},      {112, 1, 1535},     {129, 1, 1536},
        {65, 1, 1537},      {127, 1, 1038},     {200, 1, 1051},     {3072, 1, 1024},
        /* Resident B with narrow depth or an uneven last stripe. */
        {256, 1024, 128},   {288, 1029, 191},   {37, 2323, 285},    {896, 896, 896},
        {513, 1025, 2049},  {763, 1536, 6145},  {577, 1789, 3072},  {769, 2211, 4103},
        /* Three row tiles with direct B or preparation of the next
           64-column panel in groups of twelve depth terms. */
        {18, 1416, 1851},   {35, 700, 2048},    {35, 700, 2560},    {35, 1500, 2048},
        {35, 1500, 2560},   {33, 1536, 3081},   {48, 1537, 2179},   {39, 815, 4123},
        {31, 2039, 1536},   {17, 1793, 1729},   {34, 385, 6859},    {43, 1024, 4613},
        /* Pairwise reduction of four tiles and the depth check that follows. */
        {1, 1, 2047},        {5, 1, 2048},        {16, 1, 2048},      {17, 1, 2049},
        {23, 1, 2049},       {32, 1, 2047},       {33, 1, 2048},      {64, 1, 2049},
        /* Masked row groups in the last one-column tile. */
        {17, 1, 841},        {25, 1, 1088},      {29, 1, 1305},      {31, 1, 1517},
        {33, 1, 773},        {34, 1, 511},       {45, 1, 1333},      {57, 1, 1518},
        {62, 1, 1031},       {63, 1, 1079},      {89, 1, 1523},      {127, 1, 1536},
        /* Both sides of the prefetch thresholds, with and without
           row strides that map many loads to the same cache set. */
        {1279, 1, 2048},    {1280, 1, 2048},    {1638, 1, 1600},     {1639, 1, 1600},
        {3071, 1, 1024},    {3072, 1, 1024},    {1567, 1, 2039},     {1907, 1, 1665},
        /* An odd count of 64-column groups, and just enough spare tiles
           for the next depth slab with and without a short final row. */
        {1024, 1028, 4095},  {256, 1089, 3071},  {80, 640, 3072},     {80, 704, 2560},
        {81, 655, 3072},     {96, 531, 2816},    {49, 589, 1998},     {69, 1501, 1299},
        {176, 1500, 1408},   {128, 1500, 1280},  {224, 1536, 1664},   {511, 770, 3073},
        /* Balanced depth slices, complete and incomplete 64-column tiles. */
        {511, 171, 769},    {512, 128, 769},    {513, 195, 2051},   {539, 321, 4097},
        {525, 512, 3613},   {1031, 513, 1536},  {1024, 1024, 4099}, {1025, 996, 2191},
        {513, 2304, 2049},  {765, 2369, 4147},  {1536, 2350, 3137}, {2051, 2317, 2059},
        /* A narrow final stripe and one to three trailing depth terms. */
        {395, 395, 393},    {463, 463, 462},    {401, 465, 467},
        /* Contiguous and strided dot products, including a partial tile,
           the stack/heap transition and a clipped second depth slab. */
        {17, 2, 63},        {17, 2, 64},        {18, 3, 67},        {19, 4, 126},
        {23, 2, 1024},      {24, 2, 1025},      {32, 3, 657},       {31, 4, 513},
        {45, 2, 4095},      {41, 3, 4096},      {47, 4, 4097},      {519, 3, 8201},
        /* Partial vector groups and repeated depth panels. */
        {1, 511, 4151},     {2, 512, 8191},     {3, 514, 8193},     {4, 769, 12289},
        {1, 8193, 1023},    {2, 8391, 1665},    {3, 2819, 6145},    {4, 1409, 4096},
    };
    const size_t count = sizeof(cases) / sizeof(*cases);
    for (size_t i = 0; i < count; ++i)
        for (int pad = 0; pad <= 1; ++pad)
            if (!check(cases[i][0], cases[i][1], cases[i][2], pad, MIXED)) return EXIT_FAILURE;
    /* The dot can be small even when each quadrant forms large sums.
       Reversing the operands changes which output quadrants lose bits. */
    if (!check(2560, 2560, 2560, 1, SEPARATE) || !check(2560, 2560, 2560, 0, SWAPPED) ||
        !check(4096, 4096, 4096, 1, BANDS))
        return EXIT_FAILURE;
    /* The first sampled row is disjoint. The others need the wider sum. */
    if (!check(768, 768, 1536, 0, SPLIT_ROWS)) return EXIT_FAILURE;
    /* The former lower bound skipped these nearly constant sums. */
    if (!check(17, 64, 511, 1, NEAR_ONE) || !check(5, 37, 447, 0, NEAR_ONE) ||
        !check(256, 1, 4095, 0, NEAR_ONE))
        return EXIT_FAILURE;
    /* Repeated small terms can round in the same direction between
       large terms, even as the two halves of a dot cancel. */
    if (!check(4, 192, 8192, 0, PULSES) || !check(3, 384, 6143, 1, PULSES) ||
        !check(257, 4, 32640, 0, PULSES) || !check(32, 1, 4095, 0, SIGNED_PULSES) ||
        !check(1, 131, 32571, 1, SIGNED_PULSES))
        return EXIT_FAILURE;
    /* The sampled columns can all be empty. A nearly disjoint input
       may still add hundreds of terms close to one. */
    if (!check(1, 128, 16384, 0, PREFIX) || !check(2, 128, 16384, 1, COLUMN) ||
        !check(6, 12, 32768, 0, COLUMN) || !check(17, 12, 4096, 1, COLUMN) ||
        !check(17, 128, 8192, 0, PREFIX) || !check(8, 193, 769, 1, PREFIX))
        return EXIT_FAILURE;
    /* Multiple output chunks in each direction and a short final K slice. */
    if (!check(513, 129, 8195, 1, POSITIVE) || !check(17, 1025, 24577, 1, POSITIVE))
        return EXIT_FAILURE;
    /* Long biased reductions must overwrite every element, including
       the trailing rows and columns in a second workspace block. */
    if (!check(515, 514, 8195, 1, BIASED) || !check(64, 129, 16383, 0, BIASED) ||
        !check(131, 259, 24578, 1, BIASED) || !check(127, 195, 32768, 0, BIASED) ||
        !check(33, 130, 32769, 1, BIASED) || !check(49, 257, 65535, 1, BIASED))
        return EXIT_FAILURE;
    /* Each term is 0.5 + 2^-16. A naive 1024-term sum loses half the
       increments. Cross both boundaries of the wider workspace. */
    if (!check(17, 128, 4096, 1, PARALLEL) || !check(513, 515, 1025, 1, PARALLEL))
        return EXIT_FAILURE;
    if (!check(128, 1, 1088, 0, NEAR_ONE) || !check(64, 1, 1089, 0, PULSES) ||
        !check(96, 1, 1536, 0, NEAR_ONE) || !check(129, 1, 1535, 0, SIGNED_PULSES))
        return EXIT_FAILURE;
    /* Coherence checks also cover a single dot and long, thin products. */
    if (!check(1, 1, 65536, 1, PARALLEL) || !check(1, 128, 65536, 1, PARALLEL) ||
        !check(512, 32, 32768, 1, PARALLEL))
        return EXIT_FAILURE;
    /* Every fourth term vanishes. Paired sign changes keep the other
       products positive and expose excessive rounding in long panels. */
    if (!check(65, 253, 3752, 1, PERIODIC) || !check(256, 512, 5551, 0, PERIODIC) ||
        !check(32, 127, 2112, 0, PERIODIC))
        return EXIT_FAILURE;
    /* Exercise the fused leaf directly as well as the public selection.
       Odd-sized quadrants, separate strides and more than one K and N block. */
    if (!check(130, 192, 3072, 1, FUSED) || !check(374, 416, 3074, 0, FUSED) ||
        !check(254, 1024, 130, 1, FUSED) || !check(256, 1024, 128, 1, FUSED) ||
        !check(258, 1026, 130, 1, FUSED) || !check(292, 1538, 262, 1, FUSED) ||
        !check(514, 2016, 2114, 0, FUSED) || !check(512, 2050, 4098, 1, FUSED) ||
        !check(66, 130, 258, 1, FUSED) || !check(3110, 3150, 3090, 1, FUSED) ||
        !check(3104, 3168, 3459, 1, MIXED) || !check(3075, 3079, 3081, 1, MIXED))
        return EXIT_FAILURE;
    printf("Apple pipeline passed %zu cases\n", cases_run);
    return EXIT_SUCCESS;
}
