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

/* For biased inputs, compute up to eight short FP32 products at a
   time. Each product starts in an empty ZA, then adds the previous
   subtotal for the same tile. Combine these groups in binary64. */
COB_SME_INLINE void cob_partial_save(float *scratch) __arm_streaming __arm_in("za")
{
    const svcount_t all = svptrue_c32();
#pragma clang loop unroll_count(4)
    for (uint32_t t = 0; t < 16; ++t) svst1_f32_x4(all, scratch + t * 64, svread_za32_f32_vg1x4(t));
}

COB_SME_INLINE void cob_partial_restore(const float *scratch) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
#pragma clang loop unroll_count(4)
    for (uint32_t t = 0; t < 16; ++t) svadd_za32_f32_vg1x4(t, svld1_f32_x4(all, scratch + t * 64));
}

/* The double buffer is padded to complete 16 x 64 tiles. Duplicate
   the source lanes because conversion reads every other FP32 lane. */
COB_SME_INLINE void cob_partial_widen(double *sum, size_t stride,
                                      bool first) __arm_streaming __arm_in("za")
{
    const svbool_t d = svptrue_b64(), s = svptrue_b32();
    const svcount_t both = svptrue_c64();
#pragma clang loop unroll_count(2)
    for (uint32_t r = 0; r < 16; ++r) {
#define COB_WIDEN(t)                                                                               \
    do {                                                                                           \
        double *dst = sum + (size_t)r * stride + (t) * 16;                                         \
        svfloat32_t x = svread_hor_za32_f32_m(svdup_f32(0.f), s, t, r);                            \
        svfloat64_t x0 = svcvt_f64_f32_x(d, svzip1_f32(x, x));                                     \
        svfloat64_t x1 = svcvt_f64_f32_x(d, svzip2_f32(x, x));                                     \
        if (!first) {                                                                              \
            svfloat64x2_t y = svld1_f64_x2(both, dst);                                             \
            x0 = svadd_f64_x(d, x0, svget2_f64(y, 0));                                             \
            x1 = svadd_f64_x(d, x1, svget2_f64(y, 1));                                             \
        }                                                                                          \
        svst1_f64_x2(both, dst, svcreate2_f64(x0, x1));                                            \
    } while (0)
        COB_WIDEN(0);
        COB_WIDEN(1);
        COB_WIDEN(2);
        COB_WIDEN(3);
#undef COB_WIDEN
    }
}

__arm_locally_streaming __arm_new("za") static int cob_sme_partial_dot(size_t m, size_t n, size_t k,
                                                                       const float *a, size_t lda,
                                                                       const float *b, size_t ldb,
                                                                       double *sum, size_t stride,
                                                                       float *ap, size_t slab)
{
    if (svcntsw() != 16) return 0;
    _Alignas(128) float scratch[16 * 64];
    const size_t kc = slab * 8;
    float *bp = ap + 32 * kc;
    for (size_t t = 0; t < k; t += kc) {
        const size_t depth = min_size(kc, k - t);
        cob_sme_pack_columns(b + t * ldb, ldb, depth, n, bp, 64 * kc);
        for (size_t i = 0; i < m; i += 16) {
            float *left = ap + (i % 32) * kc;
            float *next = ap + (16 - i % 32) * kc;
            /* The first two output tiles transpose the next full
               16 rows of A. A narrow final stripe packs A here. */
            if (m - i < 16)
                cob_sme_pack_short_a((int)(m - i), (int)depth, a + i * lda + t, (int)lda, left);
            else if (!i || n < 128)
                for (size_t p = 0; p < depth; p += 16)
                    cob_sme_transpose(left + p * 16, a + i * lda + t + p, lda,
                                      svwhilelt_b32_u64(p, depth));
            for (size_t j = 0; j < n; j += 64) {
                for (size_t p = 0; p < depth; p += slab) {
                    const size_t chunk = min_size(slab, depth - p);
                    const float *right = bp + j * kc + p * 64;
                    svzero_za();
                    if (n >= 128 && m - i >= 32 && j < 128)
                        cob_sme_advance_a(left + p * 16, right, chunk, a + (i + 16) * lda + t + p,
                                          lda, next + p * 16, j != 0);
                    else
                        micro_kernel_1x4(left + p * 16, right, chunk);
                    if (p) cob_partial_restore(scratch);
                    if (p + chunk < depth)
                        cob_partial_save(scratch);
                    else
                        cob_partial_widen(sum + i * stride + j, stride, !t);
                }
            }
        }
    }
    return 1;
}

/* A nonzero slab selects short FP32 products followed by FP64
   accumulation. A zero slab requests FP64 throughout. */
int cob_sgemm_sme_wide(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                       float *c, int ldc, int slab)
{
    const size_t tile = slab ? 64 : 32;
    const size_t mc = min_size(512, ((size_t)m + 15) / 16 * 16);
    const size_t nc = min_size(512, ((size_t)n + tile - 1) / tile * tile);
    /* One allocation holds the accumulated tile, then both panels. */
    const size_t extra = slab ? (32 + nc) * 8 * slab * sizeof(float)
                              : (16 + nc) * 512 * sizeof(double) + 16 * 512 * sizeof(float);
    double *sum = aligned_alloc(128, mc * nc * sizeof(*sum) + extra);
    if (!sum) return 0;
    double *packed = sum + mc * nc;
    for (size_t i = 0; i < (size_t)m; i += mc) {
        const size_t rows = min_size(mc, m - i);
        const float *left = a + i * lda;
        for (size_t j = 0; j < (size_t)n; j += nc) {
            const size_t cols = min_size(nc, (size_t)n - j);
            int ok = slab ? cob_sme_partial_dot(rows, cols, k, left, lda, b + j, ldb, sum, nc,
                                                (float *)packed, slab)
                          : cob_sme_wide_dot((int)rows, (int)cols, k, left, lda, b + j, ldb, sum,
                                             nc, packed);
            if (!ok) {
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

/* Reduce four vectors of minima and maxima. Check compact buffers as
   a single long row. A strided view covers the first terms of every
   row in A or an off-diagonal region of a symmetric product. */
COB_SME_INLINE int cob_sme_below(const float *out, size_t rows, size_t max_width, size_t stride,
                                 float bound, size_t first_row, bool lower) __arm_streaming
{
    const svbool_t lanes = svptrue_b32();
    const svfloat32_t z = svdup_f32(0.f);
    svfloat32x4_t hi = svcreate4_f32(z, z, z, z), lo = hi;
    for (size_t row = 0; row < rows; ++row) {
        const float *b = out + row * stride;
        const size_t width =
            lower ? min_size(max_width, ((row + first_row) / 32 + 1) * 32) : max_width;
        for (size_t i = 0; i < width; i += 64) {
            const svfloat32x4_t v = svld1_f32_x4(svwhilelt_c32_u64(i, width, 4), b + i);
            hi = svmaxnm_f32_x4(hi, v);
            lo = svminnm_f32_x4(lo, v);
        }
    }
#define COB_PEAK(q) svmaxnm_f32_x(lanes, svget4_f32(hi, q), svneg_f32_x(lanes, svget4_f32(lo, q)))
    svfloat32_t p = svmaxnm_f32_x(lanes, COB_PEAK(0), COB_PEAK(1));
    svfloat32_t q = svmaxnm_f32_x(lanes, COB_PEAK(2), COB_PEAK(3));
#undef COB_PEAK
    return svmaxnmv_f32(lanes, svmaxnm_f32_x(lanes, p, q)) < bound;
}

__attribute__((visibility("hidden"))) __arm_locally_streaming int
cob_sme_peak_below(const float *out, size_t rows, size_t width, size_t stride, float bound)
{
    return svcntsw() == 16 && cob_sme_below(out, rows, width, stride, bound, 0, false);
}

/* Evaluate the same magnitude count as cob_sme_row_mass. Inactive
   lanes are zero, so they cannot reach a positive cutoff. Each
   integer counter receives at most 224 increments. */
__attribute__((visibility("hidden"))) __arm_locally_streaming int
cob_sme_column_mass(const float *b, size_t ldb, size_t n, size_t width, float cutoff,
                    unsigned required)
{
    if (svcntsw() != 16) return 1;
    const svbool_t lane = svptrue_b32();
    const svuint32_t zero = svdup_u32(0);
    const svfloat32_t clip = svdup_f32(cutoff);
    svuint32_t high = zero;
    for (size_t j = 0; j < n; j += 64) {
        svuint32_t a = zero, x = zero, y = zero, z = zero;
        const svcount_t live = svwhilelt_c32_u64(j, n, 4);
#pragma clang loop unroll_count(4)
        for (size_t p = 0; p < width; ++p) {
            const svfloat32x4_t v = svld1_f32_x4(live, b + p * ldb + j);
            a = svadd_n_u32_m(svacge_f32(lane, svget4_f32(v, 0), clip), a, 1);
            x = svadd_n_u32_m(svacge_f32(lane, svget4_f32(v, 1), clip), x, 1);
            y = svadd_n_u32_m(svacge_f32(lane, svget4_f32(v, 2), clip), y, 1);
            z = svadd_n_u32_m(svacge_f32(lane, svget4_f32(v, 3), clip), z, 1);
        }
        const svuint32_t ab = svmax_u32_x(lane, a, x), cd = svmax_u32_x(lane, y, z);
        high = svmax_u32_x(lane, high, svmax_u32_x(lane, ab, cd));
    }
    return svmaxv_u32(lane, high) >= required;
}

/* Collect the same four groups of twelve signs as cob_sign_row_bits.
   A predicated last load clears inactive lanes. The caller reserves
   storage in multiples of sixteen codes. */
__attribute__((visibility("hidden"))) __arm_locally_streaming int
cob_sme_column_signs(const float *b, size_t ldb, size_t n, uint64_t *out)
{
    if (svcntsw() != 16) return 0;
    svbool_t p = svptrue_b32(), q = svptrue_b64();
    for (size_t j = 0; j < n; j += 16) {
        svuint32_t x = svdup_u32(0), y = x, z = x, t = x;
        const svbool_t live = svwhilelt_b32_u64(j, n);
#pragma clang loop unroll_count(12)
        for (size_t k = 0; k < 12; k++) {
            const float *row = b + j + k * 4 * ldb;
            x = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(live, row)), x, 1);
            y = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(live, row + ldb)), y, 1);
            z = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(live, row + 2 * ldb)), z, 1);
            t = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(live, row + 3 * ldb)), t, 1);
        }
        svuint32_t lo = svlsr_n_u32_x(p, svsri_n_u32(y, x, 12), 8);
        svuint32_t hi = svlsr_n_u32_x(p, svsri_n_u32(t, z, 12), 8);
#define STORE8(IX, FN)                                                                             \
    do {                                                                                           \
        svuint64_t left = FN(lo);                                                                  \
        svuint64_t right = FN(hi);                                                                 \
        svuint64_t both = svorr_u64_x(q, left, svlsl_n_u64_x(q, right, 24));                       \
        svst1_u64(q, out + j + IX, both);                                                          \
    } while (0)
        STORE8(0, svunpklo_u64);
        STORE8(8, svunpkhi_u64);
#undef STORE8
    }
    return 1;
}

/* Match the 16-bit row key in cob_sme_signs.inc. Write a whole
   vector of keys even for the final partial group. The caller
   allocates a multiple of 16 keys and reads only the valid ones. */
__attribute__((visibility("hidden"))) __arm_locally_streaming int
cob_sme_window_signs(const float *b, size_t ldb, size_t n, uint32_t *out)
{
    if (svcntsw() != 16) return 0;
    const svbool_t all = svptrue_b32();
    for (size_t j = 0; j < n; j += 16) {
        const svbool_t active = svwhilelt_b32_u64(j, n);
        svuint32_t x = svdup_u32(0), y = x, z = x, t = x;
#pragma clang loop unroll(full)
        for (size_t k = 0; k < 4; k++) {
            const float *row = b + j + 4 * k * ldb;
            x = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(active, row)), x, 1);
            y = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(active, row + ldb)), y, 1);
            z = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(active, row + 2 * ldb)), z, 1);
            t = svsri_n_u32(svreinterpret_u32_f32(svld1_f32(active, row + 3 * ldb)), t, 1);
        }
        svuint32_t lo = svsri_n_u32(y, x, 4), hi = svsri_n_u32(t, z, 4);
        svuint32_t bits = svsri_n_u32(hi, lo, 8);
        svst1_u32(all, out + j, svlsr_n_u32_x(all, bits, 16));
    }
    return 1;
}
