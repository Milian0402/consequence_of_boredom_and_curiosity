/* These specialized controls are told B = transpose(A). Charge for writing
   both triangles. The double path also pays for converting A and C. */
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

#define ARGS                                                                                       \
    int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c, int ldc
static void mirror(size_t n, float *c, size_t ldc)
{
    for (size_t i = 0; i < n; i += 32)
        for (size_t j = 0; j <= i; j += 32)
            for (size_t r = i; r < i + 32 && r < n; ++r)
                for (size_t s = j; s < j + 32 && s < r; ++s) c[s * ldc + r] = c[r * ldc + s];
}

void rank_ssyrk(ARGS)
{
    if (m != n || !b || ldb < n) abort();
    cblas_ssyrk(CblasRowMajor, CblasLower, CblasNoTrans, n, k, 1, a, lda, 0, c, ldc);
    mirror(n, c, ldc);
}

void rank_dsyrk(ARGS)
{
    if (m != n || !b || ldb < n) abort();
    double *x = malloc((size_t)n * k * sizeof(double));
    double *y = malloc((size_t)n * n * sizeof(double));
    if (!x || !y) abort();
    for (size_t i = 0; i < (size_t)n; ++i)
        for (int p = 0; p < k; ++p) x[i * k + p] = a[i * lda + p];
    cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, n, k, 1., x, k, 0., y, n);
    for (size_t i = 0; i < (size_t)n; ++i)
        for (size_t j = 0; j <= i; ++j) c[i * ldc + j] = (float)y[i * n + j];
    mirror(n, c, ldc);
    free(x);
    free(y);
}
