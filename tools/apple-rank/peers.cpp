#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <cstdlib>
#include <cstring>
#include "sme/v5/sme-1x4-fusedpack-v51.hpp"

extern "C" void col_sgemm(int, int, int, float *, float *, float *);
extern "C" void row_sgemm(int, int, int, float *, float *, float *);
#define PARAMETERS                                                                                 \
    int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c, int ldc

// Streaming transitions invalidate vector-register contents. Inform the
// compiler once per *public* call. It saves the nonvolatile registers in
// this adapter's prologue and restores them in the epilogue.
__attribute__((always_inline)) static inline void preserve_simd()
{
    __asm__ volatile("" : : : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}

extern "C" void mp(PARAMETERS)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    row_sgemm(m, n, k, const_cast<float *>(a), const_cast<float *>(b), c);
    preserve_simd();
}
extern "C" void mpcol(PARAMETERS)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    // The column kernel accumulates into C, so include zeroing in the timer.
    std::memset(c, 0, static_cast<size_t>(m) * n * sizeof(*c));
    // Interpret the same buffers as column-major C^T = B^T A^T.
    col_sgemm(n, m, k, const_cast<float *>(b), const_cast<float *>(a), c);
    preserve_simd();
}

extern "C" void vdsp(PARAMETERS)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    vDSP_mmul(a, 1, b, 1, c, 1, m, n, k);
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
