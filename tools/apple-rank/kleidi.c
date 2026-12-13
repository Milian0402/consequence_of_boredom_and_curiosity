/* Adapt the previously qualified single-worker benchmark calling convention. */
struct mtmm_config {
    int num_threads;
};
void mtmm_sgemm_rowmajor(int, int, int, const float *, int, const float *, int, float *, int,
                         const struct mtmm_config *);
void cob_sgemm_rowmajor(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                        float *c, int ldc)
{
    const struct mtmm_config serial = {1};
    mtmm_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc, &serial);
}
