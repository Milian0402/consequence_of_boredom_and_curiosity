#include <cblas.h>
#include <string.h>

// BLIS is compiled with threading disabled. For configurable libraries,
// also check the runtime settings after selecting one thread.
#if defined(USE_ULM) || defined(USE_OPENBLAS)
int apple_rank_serial(void)
{
#if defined(USE_ULM)
    ulmblas_set_num_threads(1);
    if (ulmblas_get_num_threads() != 1) return 0;
#else
    openblas_set_num_threads(1);
    if (openblas_get_num_threads() != 1) return 0;
#ifdef CHECK_SME
    if (strcmp(openblas_get_corename(), "vortexm4")) return 0;
#else
    if (!strstr(openblas_get_config(), "OpenBLAS 0.3.34 ")) return 0;
#endif
#endif
    return 1;
}
#endif

void cob_sgemm_rowmajor(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                        float *c, int ldc)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a, lda, b, ldb, 0, c, ldc);
}
