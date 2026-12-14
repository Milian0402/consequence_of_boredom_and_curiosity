#include <cstdlib>

#define PARAMETERS int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c, int ldc

#ifdef V92
extern "C" void sgemm_(const char *, const char *, const int *, const int *, const int *,
                       const float *, const float *, const int *, const float *, const int *,
                       const float *, float *, const int *);

extern "C" void cob_sgemm_rowmajor(PARAMETERS)
{
    // B^T A^T as an ordinary column-major product in the same storage.
    const float one = 1.f, zero = 0.f;
    sgemm_("N", "N", &n, &m, &k, &one, b, &ldb, a, &lda, &zero, c, &ldc);
}
#else
#include "sme_params.hpp"

template <typename Kernel>
static void run(Kernel multiply, PARAMETERS)
{
    if (lda != k || ldb != n || ldc != n) std::abort();
    const hpc::Matrix<float> left(m, k, const_cast<float *>(a));
    const hpc::Matrix<float> right(k, n, const_cast<float *>(b));
    hpc::Matrix<float> output(m, n, c);
    multiply(left, right, output);
}

extern "C" void packed(PARAMETERS)
{
    run(hpc::bench::sme, m, n, k, a, lda, b, ldb, c, ldc);
}

extern "C" void direct(PARAMETERS)
{
    run(hpc::bench::sme_blocked, m, n, k, a, lda, b, ldb, c, ldc);
}
#endif
