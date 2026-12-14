/* Update one 32-by-32 output tile without accessing padding. */
COB_SME_INLINE void cob_reuse_resume(size_t height, size_t width, const float *c, size_t ldc,
                                     bool add) __arm_streaming __arm_inout("za")
{
    svzero_za();
    if (!add) return;
    const svbool_t lo = svwhilelt_b32_u64(0, width), hi = svwhilelt_b32_u64(16, width);
#pragma clang loop unroll_count(4)
    for (size_t i = 0; i < min_size(height, 16); i++) {
        const float *row = c + i * ldc;
        svld1_hor_za32(0, i, lo, row);
        if (width > 16) svld1_hor_za32(1, i, hi, row + 16);
    }
#pragma clang loop unroll_count(4)
    for (size_t i = 16; i < height; i++) {
        const float *row = c + i * ldc;
        svld1_hor_za32(2, i - 16, lo, row);
        if (width > 16) svld1_hor_za32(3, i - 16, hi, row + 16);
    }
}

/* The public pack format has no K padding. Consume an unpaired
   final step separately from the even-depth Gram inner loop. */
COB_SME_INLINE void cob_reuse_tile(size_t depth, const float *a,
                                   const float *b) __arm_streaming __arm_inout("za")
{
    cob_sme_accum32_even(depth & ~(size_t)1, a, b);
    if (depth & 1) {
        const svbool_t pg = svptrue_b32();
        const svcount_t all = svptrue_c32();
        const svfloat32x2_t x = svld1_f32_x2(all, a + (depth - 1) * 32);
        const svfloat32x2_t y = svld1_f32_x2(all, b + (depth - 1) * 32);
        svmopa_za32_f32_m(0, pg, pg, svget2_f32(x, 0), svget2_f32(y, 0));
        svmopa_za32_f32_m(1, pg, pg, svget2_f32(x, 0), svget2_f32(y, 1));
        svmopa_za32_f32_m(2, pg, pg, svget2_f32(x, 1), svget2_f32(y, 0));
        svmopa_za32_f32_m(3, pg, pg, svget2_f32(x, 1), svget2_f32(y, 1));
    }
}

COB_SME_INLINE void cob_reuse_store(size_t height, size_t width, float *c,
                                    size_t ldc) __arm_streaming __arm_inout("za")
{
    if (height == 32 && width == 32) {
        const svbool_t pg = svptrue_b32();
        const svcount_t all = svptrue_c32();
#pragma clang loop unroll_count(4)
        for (uint32_t r = 0; r < 16; r++) {
            svfloat32_t x = svread_hor_za32_f32_m(svdup_f32(0.f), pg, 0, r);
            svfloat32_t y = svread_hor_za32_f32_m(svdup_f32(0.f), pg, 1, r);
            svfloat32_t z = svread_hor_za32_f32_m(svdup_f32(0.f), pg, 2, r);
            svfloat32_t w = svread_hor_za32_f32_m(svdup_f32(0.f), pg, 3, r);
            svst1_f32_x2(all, c + r * ldc, svcreate2_f32(x, y));
            svst1_f32_x2(all, c + (r + 16) * ldc, svcreate2_f32(z, w));
        }
        return;
    }
    cob_sme_drain32(height, width, c, ldc, false, false, false);
}

/* Transpose 16 columns of A at a time. cob_store_pair writes
   four complete, contiguous rows in this scratch layout. */
COB_SME_INLINE void cob_reuse_pack(size_t rows, size_t d, const float *src, size_t stride,
                                   float *dst) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    if (rows < 32) svzero_za();
    for (size_t t = 0; t < d; t += 16) {
        svbool_t live = svwhilelt_b32_u64(t, d);
        size_t length = min_size(16, d - t);
        if (rows >= 16)
            cob_small_input((int)rows, (int)length, src + t, (int)stride);
        else
            for (size_t i = 0; i < rows; i++) svld1_hor_za32(0, i, live, src + i * stride + t);
        size_t i = 0;
#pragma clang loop unroll_count(4)
        for (; i + 4 <= length; i += 4)
            cob_store_pair(dst + (t + i) * 32, 32, svread_ver_za32_f32_vg4(0, i),
                           svread_ver_za32_f32_vg4(1, i));
        for (; i < length; i++) {
            svst1_ver_za32(0, i, pg, dst + (t + i) * 32);
            svst1_ver_za32(1, i, pg, dst + (t + i) * 32 + 16);
        }
    }
}

/* Both packed operands use contiguous K-by-32 panels. The packed-B
   interface supplies ordinary A rows. Transpose those into one block
   of this layout, then reuse it for all columns before advancing. */
__attribute__((visibility("hidden"))) __arm_locally_streaming __arm_new("za") int cob_sme_reuse(
    size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b, float *c, size_t ldc,
    float *scratch, size_t mc, size_t kc)
{
    if (svcntsw() != 16) return 0;
    for (size_t p = 0; p < k; p += kc) {
        const size_t depth = min_size(k - p, kc);
        for (size_t ib = 0; ib < m; ib += mc) {
            const size_t rows = min_size(m - ib, mc);
            const float *left;
            if (scratch) {
                for (size_t i = 0; i < rows; i += 32)
                    cob_reuse_pack(min_size(rows - i, 32), depth, a + (ib + i) * lda + p, lda,
                                   scratch + i * depth);
                left = scratch;
            } else {
                left = a + ib * k + p * 32;
            }
            for (size_t j = 0; j < n; j += 32) {
                const size_t width = min_size(n - j, 32);
                const float *right = b + j * k + p * 32;
                for (size_t i = 0; i < rows; i += 32) {
                    const size_t height = min_size(rows - i, 32);
                    float *out = c + (ib + i) * ldc + j;
                    /* Resume the original FP32 chain from C. Summing
                       independent K slabs changes the rounding order. */
                    cob_reuse_resume(height, width, out, ldc, p != 0);
                    cob_reuse_tile(depth, left + i * (scratch ? depth : k), right);
                    cob_reuse_store(height, width, out, ldc);
                }
            }
        }
    }
    return 1;
}
