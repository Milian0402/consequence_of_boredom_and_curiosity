/* Compensate for repeated rounding of almost-parallel products by
   widening the 16 x 32 accumulator, with no change to the public format. */
__arm_locally_streaming __arm_new("za")
    __attribute__((target("sme-f64f64"))) static int cob_sme_wide_dot(int m, int n, int k,
                                                                      const float *a, int lda,
                                                                      const float *b, int ldb,
                                                                      double *sum, size_t stride,
                                                                      double *right)
{
    if (svcntsd() != 8) return 0;
    double *left = right + 512 * stride;
    float *ap = (float *)(left + 16 * 512);
    const svbool_t d = svptrue_b64();
    const svbool_t s = svptrue_b32();
    for (size_t t = 0; t < (size_t)k; t += 512) {
        size_t depth = min_size(k - t, 512);
        const svcount_t all = svptrue_c64();
#define LO(q) svcvt_f64_f32_x(d, svzip1_f32(q, q))
#define HI(q) svcvt_f64_f32_x(d, svzip2_f32(q, q))
        for (size_t p = 0; p < depth; ++p) {
            for (size_t j = 0; j < (size_t)n; j += 32) {
                const svcount_t mask = svwhilelt_c32_u64(j, n, 2);
                svfloat32x2_t y = svld1_f32_x2(mask, b + (t + p) * ldb + j);
                svfloat32_t u = svget2_f32(y, 0), v = svget2_f32(y, 1);
                svst1_f64_x4(all, right + j * 512 + p * 32,
                             svcreate4_f64(LO(u), HI(u), LO(v), HI(v)));
            }
        }
        for (size_t i = 0; i < (size_t)m; i += 16) {
            cob_sme_pack_short_a((int)min_size(16, m - i), (int)depth, a + i * lda + t, lda, ap);
            for (size_t p = 0; p < depth; ++p) {
                svfloat32_t x = svld1_f32(s, ap + p * 16);
                svst1_f64_x2(all, left + p * 16, svcreate2_f64(LO(x), HI(x)));
            }
#undef HI
#undef LO
            for (size_t j = 0; j < (size_t)n; j += 32) {
                double *out = sum + i * stride + j;
                if (!t)
                    svzero_za();
                else {
                    for (int r = 0; r < 8; ++r) {
#define LOAD(z) svld1_hor_za64(z, r, d, out + (r + (z / 4) * 8) * stride + (z % 4) * 8)
                        LOAD(0);
                        LOAD(1);
                        LOAD(2);
                        LOAD(3);
                        LOAD(4);
                        LOAD(5);
                        LOAD(6);
                        LOAD(7);
#undef LOAD
                    }
                }
                for (size_t p = 0; p < depth; ++p) {
                    const svfloat64x2_t x = svld1_f64_x2(all, left + p * 16);
                    const svfloat64x4_t y = svld1_f64_x4(all, right + j * 512 + p * 32);
                    svfloat64_t x0 = svget2_f64(x, 0), x1 = svget2_f64(x, 1);
                    svfloat64_t y0 = svget4_f64(y, 0), y1 = svget4_f64(y, 1), y2 = svget4_f64(y, 2),
                                y3 = svget4_f64(y, 3);
                    svmopa_za64_f64_m(0, d, d, x0, y0);
                    svmopa_za64_f64_m(1, d, d, x0, y1);
                    svmopa_za64_f64_m(2, d, d, x0, y2);
                    svmopa_za64_f64_m(3, d, d, x0, y3);
                    svmopa_za64_f64_m(4, d, d, x1, y0);
                    svmopa_za64_f64_m(5, d, d, x1, y1);
                    svmopa_za64_f64_m(6, d, d, x1, y2);
                    svmopa_za64_f64_m(7, d, d, x1, y3);
                }
                for (int r = 0; r < 8; ++r) {
#define STORE(z) svst1_hor_za64(z, r, d, out + (r + (z / 4) * 8) * stride + (z % 4) * 8)
                    STORE(0);
                    STORE(1);
                    STORE(2);
                    STORE(3);
                    STORE(4);
                    STORE(5);
                    STORE(6);
                    STORE(7);
#undef STORE
                }
            }
        }
    }
    return 1;
}

int cob_sgemm_sme_wide(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                       float *c, int ldc)
{
    const size_t mc = min_size(512, ((size_t)m + 15) / 16 * 16);
    const size_t nc = min_size(512, ((size_t)n + 31) / 32 * 32);
    /* One allocation holds C, the converted B block, then A in both
       precisions. Keep the 96 KiB transpose area off the worker stack. */
    const size_t cells = (mc + 512) * nc;
    const size_t extra = 16 * 512 * (sizeof(double) + sizeof(float));
    double *sum = aligned_alloc(128, cells * sizeof(*sum) + extra);
    if (!sum) return 0;
    for (size_t i = 0; i < (size_t)m; i += mc) {
        const size_t rows = min_size(mc, m - i);
        for (size_t j = 0; j < (size_t)n; j += nc) {
            const size_t cols = min_size(nc, n - j);
            if (!cob_sme_wide_dot((int)rows, (int)cols, k, a + i * lda, lda, b + j, ldb, sum, nc,
                                  sum + mc * nc)) {
                free(sum);
                return 0;
            }
            for (size_t r = 0; r < rows; ++r)
                for (size_t x = 0; x < cols; ++x) c[(i + r) * ldc + j + x] = (float)sum[r * nc + x];
        }
    }
    free(sum);
    return 1;
}
