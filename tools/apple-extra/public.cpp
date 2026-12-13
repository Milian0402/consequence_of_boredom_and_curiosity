#include <algorithm>
#include <cstdlib>

#define PARAMETERS int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c, int ldc

#if defined(MT)
#include "mtgemm.h"

extern "C" int apple_rank_serial()
{
    return mt_select_backend(MtSme) == MtSme;
}

extern "C" void mt(PARAMETERS)
{
    mt_options opt;
    opt.backend = MtSme;
    opt.threads = 1;
    mt_sgemm(MtRowMajor, m, n, k, 1, a, lda, b, ldb, 0, c, ldc, &opt);
}

extern "C" void paper(PARAMETERS)
{
    mt_options opt;
    opt.backend = MtSme;
    opt.threads = 1;
    opt.cdirect = opt.pack4 = opt.prefetch = 0;
    mt_sgemm(MtRowMajor, m, n, k, 1, a, lda, b, ldb, 0, c, ldc, &opt);
}

#elif defined(ELECTRIC)
#include "sme_gemm_api.h"

extern "C" void direct(PARAMETERS)
{
    // This API defines C = alpha*C + beta*A*B. A stride of one between columns.
    if (gemm_sme_f32_run(m,n,k,c,1,ldc,0,a,1,lda,b,1,ldb,0.f,1.f,nullptr)) std::abort();
}

extern "C" void pack(PARAMETERS)
{
    size_t count = gemm_sme_f32_packed_b_elems(n,k);
    float *bp = static_cast<float *>(std::malloc(count*sizeof(float)));
    if (!bp) std::abort();
    gemm_sme_f32_packb(bp,b,n,k,ldb,1);
    if (gemm_sme_f32_run_packed(m,n,k,c,1,ldc,0,a,1,lda,bp,0.f,1.f,nullptr)) std::abort();
    std::free(bp);
}

#elif defined(TILES)
#include "sme2_gemm.h"

template<bool Pack> static void product(PARAMETERS)
{
    if (lda != k || ldb != n || ldc != n || (m | n | k) % 32) std::abort();
    constexpr int mr = 256, nr = 256, kc = 512;
    float *ap = static_cast<float *>(std::malloc(mr*kc*sizeof(float)));
    float *bp = Pack ? static_cast<float *>(std::malloc(nr*kc*sizeof(float))) : nullptr;
    if (!ap || (Pack && !bp)) std::abort();
    gemm_sme2<float, mr, nr, 64, 8, 2, 2, AlphaScaleCase::ONE, BetaScaleCase::ZERO, Pack, false>(
        a,b,c,m,n,k,kc,1.f,0.f,ap,bp,nullptr);
    std::free(ap);
    std::free(bp);
}

extern "C" void packed(PARAMETERS) { product<true>(m,n,k,a,lda,b,ldb,c,ldc); }
extern "C" void direct(PARAMETERS) { product<false>(m,n,k,a,lda,b,ldb,c,ldc); }
#endif
