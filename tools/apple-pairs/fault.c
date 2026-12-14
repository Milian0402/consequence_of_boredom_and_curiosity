/* Compile the two library translation units with the names of their
   allocators replaced. The test matrices themselves use malloc. */
#include "cob_gemm.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>

static int reject_at, attempts, failures;
enum { REJECT_ALL = -1, REJECT_FIRST_AND_FOURTH = -2, REJECT_INDEX = -3, REJECT_COLUMNS = -4 };
static size_t first_request;

static int reject(size_t size)
{
    if (!attempts) first_request = size;
    ++attempts;
    if (reject_at == REJECT_ALL || reject_at == attempts ||
        (reject_at == REJECT_FIRST_AND_FOURTH && (attempts == 1 || attempts == 4))) {
        ++failures;
        return 1;
    }
    return 0;
}

/* Count the optional indices separately from the packing and
   accumulation buffers, which have their own failure sequence. */
enum { PATCH_COLUMNS = 270 };
static int index_rejections;
void *test_malloc(size_t size)
{
    /* Only the saved column keys are optional in each ratio probe on
       the patch below. Keep its separate sign index available. */
    if (reject_at == REJECT_INDEX || reject_at == REJECT_ALL ||
        (reject_at == REJECT_COLUMNS && size == 3 * PATCH_COLUMNS * sizeof(uint16_t))) {
        ++index_rejections;
        return NULL;
    }
    return malloc(size);
}

void *test_aligned_alloc(size_t alignment, size_t size)
{
    return reject(size) ? NULL : aligned_alloc(alignment, size);
}

int test_posix_memalign(void **ptr, size_t alignment, size_t size)
{
    return reject(size) ? ENOMEM : posix_memalign(ptr, alignment, size);
}

enum input { SEPARATE, SPARSE, REPEATED, POSITIVE, DOTS, BIASED, LONG_PERIOD, FIXED, OFF_GRID, SHIFTED };

static int product(int m, int n, int k, enum input kind, int fail)
{
    int lda = k + 1, ldb = kind == DOTS ? n : n + 3, ldc = kind == DOTS ? n : n + 5;
    float *a = malloc((size_t)m * lda * sizeof(*a));
    float *b = malloc((size_t)k * ldb * sizeof(*b));
    float *c = malloc((size_t)m * ldc * sizeof(*c));
    if (!a || !b || !c) exit(EXIT_FAILURE);
    /* Make accidental use of the padding visible even if the caller's
       allocator happens to return zero-filled storage. */
    for (int i = 0; i < m; ++i) a[(size_t)i * lda + k] = NAN;
    double expected = 0;
    for (int p = 0; p < k; ++p) {
        float x = 1, y = 1 - 0x1p-17f;
        if (kind == SEPARATE || kind == SPARSE) {
            x = p < k / 2 ? 0x1p-15f : 1;
            y = p < k / 2;
        } else if (kind == POSITIVE || kind == BIASED || kind == LONG_PERIOD || kind == SHIFTED) {
            /* The inputs are biased but have many distinct levels. */
            /* The longer periods do not recur within one 512-term slab. */
            int pa = kind == LONG_PERIOD || kind == SHIFTED ? 521 : 149;
            int pb = kind == LONG_PERIOD || kind == SHIFTED ? 523 : 151;
            x = (p % 2 ? .25f : .875f) + (p % pa) / 8192.f;
            y = (p % 2 ? 1 : .125f) - (p % pb) / 8192.f;
            /* Preserve a positive dot but break the initial sign runs
               that would otherwise trigger the wide fallback. */
            if (kind != POSITIVE && p % 11 == 2) x = -x;
            if (kind != POSITIVE && p % 11 == (kind == SHIFTED ? 6 : 2)) y = -y;
        } else if (kind == FIXED || kind == OFF_GRID) {
            x = (121 + p % 7) * 0x1p-7f;
            y = (-128 + p % 3) * 0x1p-7f;
        } else if (kind == DOTS) {
            x = ((p * 73 + p / 71) % 127 - 63) / 64.f;
            y = ((p * 47 + p / 17) % 113 - 56) / 64.f;
        }
        for (int i = 0; i < m; ++i) a[(size_t)i * lda + p] = x;
        for (int j = 0; j < ldb; ++j)
            b[(size_t)p * ldb + j] = j >= n ? NAN : (kind == SPARSE && j >= n / 2 ? 0.f : y);
        expected += (double)x * y;
    }
    const float delta = 13 * 0x1p-8f;
    if (kind == OFF_GRID) b[(size_t)(k - 1) * ldb + n - 1] += delta;
    for (size_t p = 0; p < (size_t)m * ldc; ++p) c[p] = NAN;
    attempts = failures = 0;
    reject_at = fail;
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    reject_at = 0;
    double max = 0;
    int bad = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < ldc; ++j) {
            float value = c[(size_t)i * ldc + j];
            if (j >= n) {
                if (!isnan(value)) ++bad;
                continue;
            }
            double ref = kind == SPARSE && j >= n / 2 ? 0 : expected;
            if (kind == OFF_GRID && j == n - 1) ref += (double)a[k - 1] * delta;
            double error = fabs(value - ref);
            if (!(error <= .002)) ++bad;
            if (error > max) max = error;
        }
    }
    printf("%d x %d x %d, kind %d, requested failure %d, rejected %d of %d, %d wrong, max %.12g\n",
           m, n, k, kind, fail, failures, attempts, bad, max);
    free(a);
    free(b);
    free(c);
    if (kind == FIXED || kind == OFF_GRID) {
        const size_t padded = (size_t)((m + 15) & ~15) + ((n + 63) & ~63);
        if (first_request != padded * ((k + 63) & ~63)) return 0;
        /* The sampled rows of B only contain the even multiples.
           The valid product should finish in one allocation. Changing
           one unsampled entry must instead reach the wide fallback. */
        if (!fail && (kind == FIXED ? attempts != 1 : attempts < 2)) return 0;
    }
    const int slab = k > 2048 ? 1024 : k;
    if (kind == DOTS &&
        (attempts != 1 || first_request != (size_t)n * ((slab + 15) & ~15) * sizeof(float))) {
        fprintf(stderr, "Expected a single packing allocation, saw %d, first %zu bytes\n", attempts,
                first_request);
        return 0;
    }
    if (fail == REJECT_FIRST_AND_FOURTH && failures != 2) return 0;
    return bad == 0 && (!fail || failures);
}

/* The last few rows and columns form a patch of large dots across
   both tile boundaries. The remaining outputs stay small. A late
   allocation failure must not disturb the completed tiles or padding. */
static int patch(int fail)
{
    enum { m = 145, n = PATCH_COLUMNS, k = 4097, lda = k + 1, ldb = n + 3, ldc = n + 5 };
    float *a = malloc(m * lda * sizeof(*a));
    float *b = malloc(k * ldb * sizeof(*b));
    float *c = malloc(m * ldc * sizeof(*c));
    if (!a || !b || !c) exit(EXIT_FAILURE);
    double expected[2][2] = {{0}};
    for (int p = 0; p < k; ++p) {
        uint32_t bits = (unsigned)p * UINT32_C(0x9e3779b9) + 71u;
        bits = (bits ^ (bits >> 16)) * UINT32_C(0x7feb352d);
        float shared = (bits >> 8) * 0x1p-23f - 1.f;
        const float x[2] = {((p * 43 + 17) % 509 - 256) / 512.f, shared};
        /* Change one sign in three to stay below the input correlation
           threshold while leaving a large patch for the output test. */
        const float y[2] = {((p * 79 + 41) % 503 - 249) / 512.f, p % 3 ? shared : -shared};
        for (int i = 0; i < m; ++i) a[i * lda + p] = x[i >= 122];
        for (int j = 0; j < ldb; ++j) b[p * ldb + j] = j < n ? y[j >= 248] : NAN;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) expected[i][j] += (double)x[i] * y[j];
    }
    for (int i = 0; i < m; ++i) a[i * lda + k] = NAN;
    index_rejections = 0;
    for (int p = 0; p < m * ldc; ++p) c[p] = NAN;
    attempts = failures = 0;
    reject_at = fail;
    cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
    reject_at = 0;
    int bad = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j)
            if (!(fabs(c[i * ldc + j] - expected[i >= 122][j >= 248]) <= .002)) ++bad;
        for (int j = n; j < ldc; ++j)
            if (!isnan(c[i * ldc + j])) ++bad;
    }
    printf("Four partly filled tiles, requested failure %d, rejected %d indexes and "
           "%d of %d workspaces, %d wrong\n", fail, index_rejections, failures, attempts, bad);
    free(a);
    free(b);
    free(c);
    if (fail == REJECT_COLUMNS) return index_rejections == 2 && !failures && !bad;
    if (fail == REJECT_INDEX || fail == REJECT_ALL)
        return index_rejections == 1 && (fail == REJECT_INDEX || failures) && !bad;
    return attempts >= 4 && (!fail || failures) && !bad;
}

/* A rejection can occur before the transpose check, after preparing
   the norms, or after the FP64 path has written the first 192 rows. */
static int gram(int biased, int fail)
{
    const int m = biased ? 385 : 131, k = biased ? 513 : 1031;
    const int lda = k + 1, ldb = m + 3, ldc = m + 5;
    float *a = malloc(m * lda * sizeof(*a));
    float *b = malloc(k * ldb * sizeof(*b));
    float *c = malloc(m * ldc * sizeof(*c));
    double *ref = calloc((size_t)m * m, sizeof(*ref));
    if (!a || !b || !c || !ref) exit(EXIT_FAILURE);
    uint32_t bits = 93;
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            bits = 1664525u * bits + 1013904223u;
            float x = (bits >> 9) * 0x1p-23f;
            a[i * lda + p] = b[p * ldb + i] = biased ? .75f + x * .25f : x - .5f;
        }
        a[i * lda + k] = NAN;
    }
    for (int p = 0; p < k; ++p)
        for (int j = m; j < ldb; ++j) b[p * ldb + j] = NAN;
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < m; ++j) ref[i * m + j] += (double)a[i * lda + p] * b[p * ldb + j];
        for (int j = 0; j < ldc; ++j) c[i * ldc + j] = NAN;
    }
    attempts = failures = 0;
    reject_at = fail;
    cob_sgemm_rowmajor(m, m, k, a, lda, b, ldb, c, ldc);
    reject_at = 0;
    int bad = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j)
            if (!(fabs(c[i * ldc + j] - ref[i * m + j]) <= .002)) ++bad;
        for (int j = m; j < ldc; ++j)
            if (!isnan(c[i * ldc + j])) ++bad;
    }
    printf("Gram %s, requested failure %d, rejected %d of %d, first %zu, %d wrong\n",
           biased ? "biased" : "mixed", fail, failures, attempts, first_request, bad);
    free(a);
    free(b);
    free(c);
    free(ref);
    if (!biased && first_request != (size_t)((m + 15) & ~15) * sizeof(double)) return 0;
    return !bad && (fail ? failures > 0 : attempts == (biased ? 3 : 2));
}

/* An unavailable A panel must leave the packed inputs reusable.
   Reject the first scratch buffer and then all scratch allocations. */
static int packed(int fail)
{
    enum { m = 37, n = 67, k = 257, stride = n + 6 };
    float *a = malloc(sizeof(float) * m * k);
    float *b = malloc(sizeof(float) * n * k);
    float *c = malloc(sizeof(float) * m * stride);
    if (!a || !b || !c) exit(EXIT_FAILURE);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[i * k + p] = (float)(i % 7 - 3);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[p * n + j] = (float)(j % 5 - 2);
    cob_packed_a_f32 pa = {0};
    cob_packed_b_f32 pb = {0};
    if (cob_sgemm_pack_a(&pa, m, k, a, k) || cob_sgemm_pack_b(&pb, k, n, b, n)) exit(EXIT_FAILURE);
    int ok = 1;
    for (int both = 0; both <= 1; ++both) {
        for (int i = 0; i < m * stride; ++i) c[i] = -98765.f;
        attempts = failures = index_rejections = 0;
        reject_at = fail;
        if (both)
            cob_sgemm_rowmajor_packed_ab(m, n, k, &pa, &pb, c, stride);
        else
            cob_sgemm_rowmajor_packed_b(m, n, k, a, k, &pb, c, stride);
        reject_at = 0;
        if (both)
            ok &= !attempts && !index_rejections;
        else
            ok &= fail ? (failures != 0) : (attempts == 1 && !failures);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) ok &= c[i * stride + j] == k * (i % 7 - 3) * (j % 5 - 2);
            for (int j = n; j < stride; ++j) ok &= c[i * stride + j] == -98765.f;
        }
    }
    printf("Packed B and AB, requested failure %d, %s\n", fail, ok ? "passed" : "failed");
    cob_sgemm_free_packed_a(&pa);
    cob_sgemm_free_packed_b(&pb);
    free(a);
    free(b);
    free(c);
    return ok;
}

int main(void)
{
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2p1", &sme, &size, NULL, 0) || !sme) {
        fputs("Requires an Apple Silicon CPU with SME2.1\n", stderr);
        return EXIT_FAILURE;
    }
    /* Normal execution, a rejected sparse workspace, a short repeated
       sum, failure of every allocation, then a late partial-product failure. */
    int ok = product(2560, 2560, 2560, SEPARATE, 0);
    ok &= product(2560, 2560, 2560, SPARSE, 1);
    ok &= product(17, 64, 511, REPEATED, 0);
    ok &= product(19, 129, 4096, REPEATED, REJECT_ALL);
    ok &= product(128, 511, 9216, POSITIVE, 1);
    ok &= product(67, 521, 16383, BIASED, 0);
    ok &= product(65, 130, 32769, BIASED, REJECT_ALL);
    ok &= product(512, 1533, 9216, BIASED, 1);
    ok &= product(67, 521, 16383, LONG_PERIOD, 0);
    ok &= product(65, 130, 32769, LONG_PERIOD, REJECT_ALL);
    /* Matching signs trigger FP64 and the stack-only fallback. With
       staggered signs the product stays biased but uses short sums.
       Reject the combined workspace, let the fallback write its
       first partial product, then reject the next panel. */
    ok &= product(512, 1533, 9216, LONG_PERIOD, REJECT_ALL);
    ok &= product(512, 1533, 9216, SHIFTED, REJECT_FIRST_AND_FOURTH);
    /* If the deinterleave buffer fails, keep the short-dot accuracy
       bound with a stack-only wide sum. These dots are exact. */
    for (int n = 2; n <= 4; ++n) ok &= product(37, n, 1279, DOTS, REJECT_ALL);
    for (int n = 3; n <= 4; ++n) ok &= product(7, n, 3071, DOTS, REJECT_ALL);
    /* The checked integer product must reject before updating C.
       Exercise the wide fallback with and without its workspace. */
    int integer = 0;
    size = sizeof(integer);
    if (!sysctlbyname("hw.optional.arm.SME_I8I32", &integer, &size, NULL, 0) && integer) {
        ok &= product(131, 197, 1281, FIXED, 0);
        ok &= product(131, 197, 1281, FIXED, 1);
        ok &= product(131, 197, 1281, FIXED, REJECT_ALL);
        ok &= product(131, 197, 1281, OFF_GRID, 0);
        ok &= product(131, 197, 1281, OFF_GRID, 2);
    }
    ok &= gram(0, 0);
    ok &= gram(0, 1);
    ok &= gram(0, 2);
    ok &= gram(0, REJECT_ALL);
    int f64 = 0;
    size = sizeof(f64);
    if (!sysctlbyname("hw.optional.arm.FEAT_SME_F64F64", &f64, &size, NULL, 0) && f64) {
        ok &= gram(1, 0);
        ok &= gram(1, 2);
    }
    ok &= patch(0);
    ok &= patch(3);
    ok &= patch(REJECT_COLUMNS);
    ok &= patch(REJECT_INDEX);
    ok &= patch(REJECT_ALL);
    ok &= packed(0);
    ok &= packed(1);
    ok &= packed(REJECT_ALL);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
