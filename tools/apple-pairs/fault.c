/* Compile the two library translation units with the names of their
   aligned allocators replaced. The test matrices themselves use malloc. */
#include "cob_gemm.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>

static int reject_at, attempts, failures;

static int reject(void)
{
    ++attempts;
    if (reject_at && (reject_at < 0 || reject_at == attempts)) {
        ++failures;
        return 1;
    }
    return 0;
}

void *test_aligned_alloc(size_t alignment, size_t size)
{
    return reject() ? NULL : aligned_alloc(alignment, size);
}

int test_posix_memalign(void **ptr, size_t alignment, size_t size)
{
    return reject() ? ENOMEM : posix_memalign(ptr, alignment, size);
}

enum input { SEPARATE, SPARSE, REPEATED, POSITIVE };

static int product(int m, int n, int k, enum input kind, int fail)
{
    int lda = k + 1, ldb = n + 3, ldc = n + 5;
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
        } else if (kind == POSITIVE) {
            x = p % 2 ? .25f : .875f;
            y = p % 2 ? 1 : .125f;
        }
        for (int i = 0; i < m; ++i) a[(size_t)i * lda + p] = x;
        for (int j = 0; j < ldb; ++j)
            b[(size_t)p * ldb + j] = j >= n ? NAN : (kind == SPARSE && j >= n / 2 ? 0.f : y);
        expected += (double)x * y;
    }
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
    return bad == 0 && (!fail || failures);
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
    ok &= product(19, 129, 4096, REPEATED, -1);
    ok &= product(512, 1533, 9216, POSITIVE, 3);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
