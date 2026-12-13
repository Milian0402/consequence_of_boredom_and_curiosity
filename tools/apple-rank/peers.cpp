#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <cstdlib>
#include "sme/v5/sme-1x4-fusedpack-v51.hpp"

extern "C" void row_sgemm(int, int, int, float *, float *, float *);
#define PARAMETERS                                                                                 \
    int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c, int ldc

extern "C" void mp(PARAMETERS)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    row_sgemm(m, n, k, const_cast<float *>(a), const_cast<float *>(b), c);
}
extern "C" void maxmul(PARAMETERS)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    using namespace SMEKernels1x4FusedPackV51;
    if (run_multiplication(a, b, c, m, k, n) != Support::Native) std::abort();
}
extern "C" void apple(PARAMETERS)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a, lda, b, ldb, 0, c, ldc);
}
