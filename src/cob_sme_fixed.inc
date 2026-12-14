/* Exact fixed-point products for FP32 matrices on a common binary
   grid per operand. Every call starts from the original FP32 inputs.
   A failed check or allocation leaves C intact for the caller. */
enum { COB_FIXED_M = 128, COB_FIXED_N = 256 };

/* A step is a power of two. At 1.5 * 2^23 * step the FP32 spacing is
   exactly one step. The low bits of the biased value give the signed
   integer. Reconstruct the float from the packed low byte or halfword
   and compare all its bits with the input, including signed zeros.
   The sample that suggested a scale never decides correctness. */
COB_SME_INLINE svint32_t cob_sme_fixed_convert(svfloat32_t x, float step, int count,
                                               svuint32_t *bad) __arm_streaming
{
    const svbool_t pg = svptrue_b32();
    const float offset = 0x1.8p23f * step;
    const svfloat32_t sum = svadd_n_f32_x(pg, x, offset);
    const svint32_t v = svreinterpret_s32_f32(sum);
    const svint32_t cut = count == 4 ? svextb_s32_x(pg, v) : svexth_s32_x(pg, v);
    const svfloat32_t check = svmul_n_f32_x(pg, svcvt_f32_s32_x(pg, cut), step);
    if (count == 2) {
        svbool_t high = svcmpgt_n_s32(pg, svabs_s32_x(pg, cut), 128);
        *bad = svsel_u32(high, svdup_u32(1), *bad);
    }
    const svuint32_t diff = sveor_u32_x(pg, svreinterpret_u32_f32(check), svreinterpret_u32_f32(x));
    *bad = svorr_u32_x(pg, *bad, diff);
    return v;
}

/* One word holds four successive K values (two in the halfword
   layout). A starts as a row, so concatenate its low bytes. For B
   interleave successive rows of the same output columns instead. */
COB_SME_INLINE svint32_t cob_sme_fixed_group(svint32_t a, svint32_t b, svint32_t c, svint32_t d,
                                             int count, int right) __arm_streaming
{
    svint16_t x = svreinterpret_s16_s32(a), y = svreinterpret_s16_s32(b);
    if (count == 2) return svreinterpret_s32_s16(right ? svtrn1_s16(x, y) : svuzp1_s16(x, y));
    svint16_t z = svreinterpret_s16_s32(c), w = svreinterpret_s16_s32(d);
    if (right) {
        svint16_t r0 =
            svreinterpret_s16_s8(svtrn1_s8(svreinterpret_s8_s16(x), svreinterpret_s8_s16(y)));
        svint16_t r1 =
            svreinterpret_s16_s8(svtrn1_s8(svreinterpret_s8_s16(z), svreinterpret_s8_s16(w)));
        return svreinterpret_s32_s16(svtrn1_s16(r0, r1));
    }
    svint8_t r0 = svreinterpret_s8_s16(svuzp1_s16(x, y));
    svint8_t r1 = svreinterpret_s8_s16(svuzp1_s16(z, w));
    return svreinterpret_s32_s8(svuzp1_s8(r0, r1));
}

COB_SME_INLINE int cob_sme_fixed_pack_a(size_t m, size_t k, const float *a, size_t lda, int32_t *ap,
                                        size_t kc, float step,
                                        int count) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t all = svptrue_c32();
    svuint32_t bad = svdup_u32(0);
    /* Predication zeroes the extra K terms. Repeat the last row in
       the bottom tile. Only rows of the original matrix are stored. */
    for (size_t i = 0; i < m; i += 16) {
        for (size_t p = 0; p < k; p += 16 * count) {
            const svcount_t mask =
                count == 4 ? svwhilelt_c32_u64(p, k, 4) : svwhilelt_c32_u64(p, k, 2);
            for (int r = 0; r < 16; r++) {
                const float *row = a + min_size(m - 1, i + r) * lda + p;
                svint32_t x, y, z, w;
                if (count == 4) {
                    const svfloat32x4_t v = svld1_f32_x4(mask, row);
                    x = cob_sme_fixed_convert(svget4_f32(v, 0), step, count, &bad);
                    y = cob_sme_fixed_convert(svget4_f32(v, 1), step, count, &bad);
                    z = cob_sme_fixed_convert(svget4_f32(v, 2), step, count, &bad);
                    w = cob_sme_fixed_convert(svget4_f32(v, 3), step, count, &bad);
                } else {
                    const svfloat32x2_t v = svld1_f32_x2(mask, row);
                    x = cob_sme_fixed_convert(svget2_f32(v, 0), step, count, &bad);
                    y = cob_sme_fixed_convert(svget2_f32(v, 1), step, count, &bad);
                    z = w = x;
                }
                svwrite_hor_za32_s32_m(0, r, pg, cob_sme_fixed_group(x, y, z, w, count, 0));
            }
            int32_t *dst = ap + i * kc + p / count * 16;
            for (int r = 0; r < 16; r += 4)
                svst1_s32_x4(all, dst + 16 * r, svread_ver_za32_s32_vg4(0, r));
        }
        if (svmaxv_u32(pg, bad) != 0) return 0;
    }
    return 1;
}

COB_SME_INLINE int cob_sme_fixed_pack_b(size_t n, size_t k, const float *b, size_t ldb, int32_t *bp,
                                        size_t kc, float step, int count) __arm_streaming
{
    const svbool_t pg = svptrue_b32();
    svuint32_t bad = svdup_u32(0);
    /* B values corresponding to the zero padding of A have no effect.
       Reuse a valid row so every load stays inside the matrix. */
    for (size_t p = 0; p < kc * count; p += count) {
        const float *x0 = b + min_size(p, k - 1) * ldb, *x1 = b + min_size(p + 1, k - 1) * ldb;
        const float *x2 = b + min_size(p + 2, k - 1) * ldb, *x3 = b + min_size(p + 3, k - 1) * ldb;
        for (size_t j = 0; j < n; j += 64) {
            const svcount_t mask = svwhilelt_c32_u64(j, n, 4);
            const svfloat32x4_t r0 = svld1_f32_x4(mask, x0 + j), r1 = svld1_f32_x4(mask, x1 + j);
            const svfloat32x4_t r2 = count == 4 ? svld1_f32_x4(mask, x2 + j) : r0;
            const svfloat32x4_t r3 = count == 4 ? svld1_f32_x4(mask, x3 + j) : r1;
            int32_t *out = bp + j * kc + p / count * 64;
#define PACK(d)                                                                                    \
    do {                                                                                           \
        svint32_t x = cob_sme_fixed_convert(svget4_f32(r0, d), step, count, &bad);                 \
        svint32_t y = cob_sme_fixed_convert(svget4_f32(r1, d), step, count, &bad);                 \
        svint32_t z =                                                                              \
            count == 4 ? cob_sme_fixed_convert(svget4_f32(r2, d), step, count, &bad) : x;          \
        svint32_t w =                                                                              \
            count == 4 ? cob_sme_fixed_convert(svget4_f32(r3, d), step, count, &bad) : y;          \
        svst1_s32(pg, out + 16 * d, cob_sme_fixed_group(x, y, z, w, count, 1));                    \
    } while (0)
            PACK(0);
            PACK(1);
            PACK(2);
            PACK(3);
#undef PACK
        }
    }
    return svmaxv_u32(pg, bad) == 0;
}

COB_SME_INLINE void cob_sme_fixed_tile(size_t depth, const int32_t *a, const int32_t *b,
                                       int count) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b8();
    const svcount_t all = svptrue_c32();
    svzero_za();
#pragma clang loop unroll_count(2)
    for (size_t t = 0; t < depth; t += 4) {
        svint32x4_t left = svld1_s32_x4(all, a + 16 * t);
#pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            svint32x4_t right = svld1_s32_x4(all, b + 64 * (t + p));
#define MULTIPLY(ix, row)                                                                          \
    do {                                                                                           \
        if (count == 4)                                                                            \
            svmopa_za32_s8_m(ix, pg, pg, svreinterpret_s8_s32(row),                                \
                             svreinterpret_s8_s32(svget4_s32(right, ix)));                         \
        else                                                                                       \
            svmopa_za32_s16_m(ix, pg, pg, svreinterpret_s16_s32(row),                              \
                              svreinterpret_s16_s32(svget4_s32(right, ix)));                       \
    } while (0)
            svint32_t x = svget4_s32(left, 0);
            if (p == 1) x = svget4_s32(left, 1);
            if (p == 2) x = svget4_s32(left, 2);
            if (p == 3) x = svget4_s32(left, 3);
            MULTIPLY(0, x);
            MULTIPLY(1, x);
            MULTIPLY(2, x);
            MULTIPLY(3, x);
#undef MULTIPLY
        }
    }
}

COB_SME_INLINE void cob_sme_fixed_store(float *c, size_t ldc, float scale, size_t rows,
                                        size_t cols) __arm_streaming __arm_in("za")
{
    const svbool_t pg = svptrue_b32();
    for (uint32_t r = 0; r < rows; ++r) {
#define WRITE(tile)                                                                                \
    do {                                                                                           \
        svint32_t num = svread_hor_za32_s32_m(svdup_s32(0), pg, tile, r);                          \
        svfloat32_t value = svmul_n_f32_x(pg, svcvt_f32_s32_x(pg, num), scale);                    \
        if (cols > 16 * tile)                                                                      \
            svst1_f32(svwhilelt_b32_u64(16 * tile, cols), c + (size_t)r * ldc + 16 * tile, value); \
    } while (0)
        WRITE(0);
        WRITE(1);
        WRITE(2);
        WRITE(3);
#undef WRITE
    }
}

COB_SME_INLINE int cob_sme_fixed_multiply(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                          const float *b, size_t ldb, float *c, size_t ldc,
                                          int32_t *packed, int count, float step_a,
                                          float step_b) __arm_streaming __arm_inout("za")
{
    const size_t kc = ((k + count * 16 - 1) / (count * 16)) * 16;
    int32_t *ap = packed, *bp = packed + ((m + 15) / 16) * 16 * kc;
    if (!cob_sme_fixed_pack_a(m, k, a, lda, ap, kc, step_a, count)) return 0;
    if (!cob_sme_fixed_pack_b(n, k, b, ldb, bp, kc, step_b, count)) return 0;
    for (size_t jb = 0; jb < n; jb += COB_FIXED_N) {
        const size_t jend = min_size(n, jb + COB_FIXED_N);
        for (size_t ib = 0; ib < m; ib += COB_FIXED_M) {
            const size_t iend = min_size(m, ib + COB_FIXED_M);
            for (size_t j = jb; j < jend; j += 64)
                for (size_t i = ib; i < iend; i += 16) {
                    cob_sme_fixed_tile(kc, ap + i * kc, bp + j * kc, count);
                    cob_sme_fixed_store(c + i * ldc + j, ldc, step_a * step_b, min_size(m - i, 16),
                                        min_size(n - j, 64));
                }
        }
    }
    return 1;
}

__arm_locally_streaming __arm_new("za") static int cob_sme_fixed_entry(
    size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b, size_t ldb, float *c,
    size_t ldc, int32_t *packed, int count, float step_a, float step_b)
{
    if (svcntsw() != 16) return 0;
    if (count == 4)
        return cob_sme_fixed_multiply(m, n, k, a, lda, b, ldb, c, ldc, packed, 4, step_a, step_b);
    return cob_sme_fixed_multiply(m, n, k, a, lda, b, ldb, c, ldc, packed, 2, step_a, step_b);
}

/* Normal binary32 powers of two from 2^-16 through 2^15. */
static int cob_sme_fixed_valid(float step)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &step, sizeof(bits));
    return bits >= UINT32_C(0x37800000) && bits <= UINT32_C(0x47000000) &&
           !(bits & UINT32_C(0x007fffff));
}

/* The maximum dot magnitude, including every partial sum, is
   65536 * 128^2 = 2^30. Convert the final integer to FP32 just once.
   The two power-of-two steps have a product in [2^-32, 2^30], so
   applying it introduces neither another rounding nor a range error. */
int cob_sgemm_sme_fixed(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                        float *c, int ldc, int count, float step_a, float step_b)
{
    if (k > 65536 || k <= 0 || m <= 0 || n <= 0 || (count != 2 && count != 4) || lda < k ||
        ldb < n || ldc < n || !a || !b || !c || !cob_sme_fixed_valid(step_a) ||
        !cob_sme_fixed_valid(step_b))
        return 0;
    const size_t padded_m = ((size_t)m + 15) / 16 * 16;
    const size_t padded_n = ((size_t)n + 63) / 64 * 64;
    const size_t kc = ((k + count * 16 - 1) / (count * 16)) * 16;
    const size_t need = (padded_m + padded_n) * kc * sizeof(int32_t);
    if (need > 128u * 1024 * 1024) return 0;
    int32_t *mem = aligned_alloc(128, need);
    if (!mem) return 0;
    int ok = cob_sme_fixed_entry(m, n, k, a, lda, b, ldb, c, ldc, mem, count, step_a, step_b);
    free(mem);
    return ok;
}
