/* One streaming thread, two alternating B buffers. Compute a group
   and pack the next one in the same pass through the inner loop.
   Each group consists of one, two or four contiguous Kc x 64 panels. */

#define COB_MOPA(lane)                                                                             \
    do {                                                                                           \
        svfloat32x4_t bv = svld1_f32_x4(all, right + lane * 64);                                   \
        svfloat32_t ax = svget4_f32(av, lane);                                                     \
        svmopa_za32_f32_m(0, pg, pg, ax, svget4_f32(bv, 0));                                       \
        svmopa_za32_f32_m(1, pg, pg, ax, svget4_f32(bv, 1));                                       \
        svmopa_za32_f32_m(2, pg, pg, ax, svget4_f32(bv, 2));                                       \
        svmopa_za32_f32_m(3, pg, pg, ax, svget4_f32(bv, 3));                                       \
    } while (0)

COB_SME_INLINE void cob_sme_dot4(svfloat32x4_t av,
                                 const float *right) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
    const svbool_t pg = svptrue_b32();
    COB_MOPA(0);
    COB_MOPA(1);
    COB_MOPA(2);
    COB_MOPA(3);
}
#undef COB_MOPA

/* One output tile covers 16 rows and 64 columns. Split the rows of the next
   B block equally among the output tiles. Each trip copies 256 adjacent
   floats of B and computes 4 * rate outer products for the current tile.
   All four panels of the destination are complete before we swap buffers.
   A Strassen panel may load a second quadrant at a signed offset.
   In the ordinary path both the offset and its coefficient are zero. */
COB_SME_INLINE void cob_sme_advance_sum(const float *ap, const float *bp, size_t depth,
                                        const float *src, size_t ldb, float *dst, size_t panel,
                                        size_t rate, ptrdiff_t delta,
                                        int sign) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
    const size_t count = depth / (4 * rate);
    for (size_t i = 0; i < count; ++i) {
        if (i + 4 < count) {
            const float *ahead = src + (i + 4) * ldb;
            for (size_t line = 0; line < 256; line += 32) {
                __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead + line));
                if (sign) __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead + delta + line));
            }
        }
        if (rate == 2) {
#pragma clang loop unroll(full)
            for (size_t j = 0; j < 4; j += 2) {
                size_t p = (4 * i + j) * 2;
                svfloat32x4_t lo = load_four(src + i * ldb + j * 64, delta, sign, all);
                svfloat32x4_t hi = load_four(src + i * ldb + j * 64 + 64, delta, sign, all);
                cob_sme_dot4(svld1_f32_x4(all, ap + p * 16), bp + p * 64);
                svst1_f32_x4(all, dst + j * panel + i * 64, lo);
                svst1_f32_x4(all, dst + (j + 1) * panel + i * 64, hi);
            }
            continue;
        }
#pragma clang loop unroll(full)
        for (size_t j = 0; j < 4; ++j) {
            const size_t p = (4 * i + j) * rate;
            svfloat32x4_t next = load_four(src + i * ldb + j * 64, delta, sign, all);
            svfloat32x4_t av = svld1_f32_x4(all, ap + p * 16);
            cob_sme_dot4(av, bp + p * 64);
            svst1_f32_x4(all, dst + j * panel + i * 64, next);
            if (rate == 8) cob_sme_dot4(svld1_f32_x4(all, ap + (p + 4) * 16), bp + (p + 4) * 64);
        }
    }
}

COB_SME_INLINE void cob_sme_advance(const float *ap, const float *bp, size_t depth,
                                    const float *src, size_t ldb, float *dst, size_t panel,
                                    size_t rate) __arm_streaming __arm_inout("za")
{
    cob_sme_advance_sum(ap, bp, depth, src, ldb, dst, panel, rate, 0, 0);
}

COB_SME_INLINE void cob_sme_pack_columns(const float *b, size_t ldb, size_t k, size_t n, float *bp,
                                         size_t panel) __arm_streaming
{
    const svcount_t all = svptrue_c32();
    for (size_t p = 0; p < k; ++p) {
        for (size_t j = 0; j < n; j += 64) {
            const svcount_t live = n - j >= 64 ? all : svwhilelt_c32_u64(0, n - j, 4);
            svst1_f32_x4(all, bp + (j / 64) * panel + p * 64, svld1_f32_x4(live, b + p * ldb + j));
        }
    }
}

/* Read four rows of each of the four adjacent ZA tiles into consecutive
   groups of registers. SME2 can store each complete row with one strided
   register list. Bind the inputs individually so the compiler sees the
   ZA dependencies without copying each row into four adjacent registers.
   Use non-temporal stores only for one-pass output, never partial sums. */
COB_SME_INLINE void cob_sme_stream_store(float *c, size_t ldc) __arm_streaming __arm_in("za")
{
#pragma clang loop unroll(full)
    for (uint32_t r = 0; r < 16; r += 4) {
#define COB_BIND(reg, v, lane) register svfloat32_t v##reg __asm__("z" #reg) = svget4_f32(v, lane)
#define COB_BIND_TILE(tile, x, a, b, d, e)                                                         \
    svfloat32x4_t x = svread_hor_za32_f32_vg4(tile, r);                                            \
    COB_BIND(a, x, 0);                                                                             \
    COB_BIND(b, x, 1);                                                                             \
    COB_BIND(d, x, 2);                                                                             \
    COB_BIND(e, x, 3)
        COB_BIND_TILE(0, v, 16, 17, 18, 19);
        COB_BIND_TILE(1, w, 20, 21, 22, 23);
        COB_BIND_TILE(2, x, 24, 25, 26, 27);
        COB_BIND_TILE(3, y, 28, 29, 30, 31);
#undef COB_BIND_TILE
#undef COB_BIND
        __asm__ volatile(
            "ptrue pn8.s\n\t"
            "stnt1w {z16.s, z20.s, z24.s, z28.s}, pn8, [%0]\n\t"
            "stnt1w {z17.s, z21.s, z25.s, z29.s}, pn8, [%0, %1, lsl #2]\n\t"
            "stnt1w {z18.s, z22.s, z26.s, z30.s}, pn8, [%0, %2, lsl #2]\n\t"
            "stnt1w {z19.s, z23.s, z27.s, z31.s}, pn8, [%0, %3, lsl #2]" ::"r"(c + r * ldc),
            "r"(ldc), "r"(ldc * 2), "r"(ldc * 3), "w"(v16), "w"(v17), "w"(v18), "w"(v19), "w"(w20),
            "w"(w21), "w"(w22), "w"(w23), "w"(x24), "w"(x25), "w"(x26), "w"(x27), "w"(y28),
            "w"(y29), "w"(y30), "w"(y31)
            : "memory", "p8");
    }
}

COB_SME_INLINE void cob_sme_finish_tile(float *c, size_t ldc, size_t rows, size_t cols, bool first,
                                        bool stream) __arm_streaming __arm_inout("za")
{
    if (rows == 16 && cols == 64) {
        if (!first) add_c_into_za(c, ldc);
        if (stream)
            cob_sme_stream_store(c, ldc);
        else
            store_za(c, ldc);
    } else {
        cob_sme_write_short_c((int)rows, (int)cols, c, (int)ldc, first);
    }
}

COB_SME_INLINE svfloat32_t cob_sme_left_value(const float *row, svbool_t live, ptrdiff_t delta,
                                              int sign) __arm_streaming
{
    svfloat32_t x = svld1_f32(live, row);
    if (!sign) return x;
    svfloat32_t y = svld1_f32(live, row + delta);
    return sign > 0 ? svadd_f32_x(live, x, y) : svsub_f32_x(live, x, y);
}

/* Interleave rows 0,4,8,12, then 1,5,9,13, etc. A second four-way
   zip gives columns in order. All of ZA remains available to the product.
   On an edge, map inactive lanes to row zero. The height is positive,
   rows accumulate independently and only live rows are stored. */
COB_SME_INLINE svfloat32x4_t cob_sme_zip_rows(const float *a, size_t lda, size_t height,
                                              svbool_t live, size_t row, ptrdiff_t delta,
                                              int sign) __arm_streaming
{
#define COB_ROW(i) cob_sme_left_value(a + ((i) < height ? (i) : 0) * lda, live, delta, sign)
    return svzip_f32_x4(
        svcreate4_f32(COB_ROW(row), COB_ROW(row + 4), COB_ROW(row + 8), COB_ROW(row + 12)));
#undef COB_ROW
}

#define COB_COLUMNS(i)                                                                             \
    svzip_f32_x4(                                                                                  \
        svcreate4_f32(svget4_f32(r0, i), svget4_f32(r1, i), svget4_f32(r2, i), svget4_f32(r3, i)))

COB_SME_INLINE void cob_sme_transpose_sum(size_t height, float *dst, const float *a, size_t lda,
                                          svbool_t live, ptrdiff_t delta, int sign) __arm_streaming
{
    const svcount_t all = svptrue_c32();
    svfloat32x4_t r0 = cob_sme_zip_rows(a, lda, height, live, 0, delta, sign);
    svfloat32x4_t r1 = cob_sme_zip_rows(a, lda, height, live, 1, delta, sign);
    svfloat32x4_t r2 = cob_sme_zip_rows(a, lda, height, live, 2, delta, sign);
    svfloat32x4_t r3 = cob_sme_zip_rows(a, lda, height, live, 3, delta, sign);
    svst1_f32_x4(all, dst, COB_COLUMNS(0));
    svst1_f32_x4(all, dst + 64, COB_COLUMNS(1));
    svst1_f32_x4(all, dst + 128, COB_COLUMNS(2));
    svst1_f32_x4(all, dst + 192, COB_COLUMNS(3));
}

COB_SME_INLINE void cob_sme_transpose(float *dst, const float *a, size_t lda,
                                      svbool_t live) __arm_streaming
{
    cob_sme_transpose_sum(16, dst, a, lda, live, 0, 0);
}

/* Narrow outputs have no reuse for packed A. Feed four transposed
   columns directly into the outer products. One or two bands of
   16 output columns get four or two partial sums. Wider tiles
   need only one set of accumulators. */
COB_SME_INLINE void cob_sme_narrow_step(svfloat32x4_t av, const float *b, size_t ldb, size_t width,
                                        size_t start, size_t depth,
                                        unsigned bands) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t low = svwhilelt_b32_u64(0, width);
    const svcount_t both = svwhilelt_c32_u64(0, width, 2);
#define COB_NARROW_LANE(i, tile)                                                                   \
    do {                                                                                           \
        if (start + (i) >= depth) break;                                                           \
        const float *row = b + (start + (i)) * ldb;                                                \
        svfloat32_t x = svget4_f32(av, i);                                                         \
        if (bands >= 3) {                                                                          \
            svfloat32x4_t y = svld1_f32_x4(svwhilelt_c32_u64(0, width, 4), row);                   \
            svmopa_za32_f32_m(0, all, all, x, svget4_f32(y, 0));                                   \
            svmopa_za32_f32_m(1, all, all, x, svget4_f32(y, 1));                                   \
            svmopa_za32_f32_m(2, all, all, x, svget4_f32(y, 2));                                   \
            if (bands == 4) svmopa_za32_f32_m(3, all, all, x, svget4_f32(y, 3));                   \
        } else if (bands == 2) {                                                                   \
            svfloat32x2_t y = svld1_f32_x2(both, row);                                             \
            svmopa_za32_f32_m(tile, all, all, x, svget2_f32(y, 0));                                \
            svmopa_za32_f32_m(tile + 1, all, all, x, svget2_f32(y, 1));                            \
        } else {                                                                                   \
            svmopa_za32_f32_m(i, all, all, x, svld1_f32(low, row));                                \
        }                                                                                          \
    } while (0)
    COB_NARROW_LANE(0, 0);
    COB_NARROW_LANE(1, 2);
    COB_NARROW_LANE(2, 0);
    COB_NARROW_LANE(3, 2);
#undef COB_NARROW_LANE
}

COB_SME_INLINE void cob_sme_narrow_block(const float *a, size_t lda, const float *b, size_t ldb,
                                         size_t height, size_t width, size_t depth, unsigned bands,
                                         float *packed) __arm_streaming __arm_inout("za")
{
    const svbool_t live = svwhilelt_b32_u64(0, depth);
    svfloat32x4_t r0 = cob_sme_zip_rows(a, lda, height, live, 0, 0, 0);
    svfloat32x4_t r1 = cob_sme_zip_rows(a, lda, height, live, 1, 0, 0);
    svfloat32x4_t r2 = cob_sme_zip_rows(a, lda, height, live, 2, 0, 0);
    svfloat32x4_t r3 = cob_sme_zip_rows(a, lda, height, live, 3, 0, 0);
    const svfloat32x4_t v0 = COB_COLUMNS(0);
    const svfloat32x4_t v1 = COB_COLUMNS(1);
    const svfloat32x4_t v2 = COB_COLUMNS(2);
    const svfloat32x4_t v3 = COB_COLUMNS(3);
    if (packed) svst1_f32_x4(svptrue_c32(), packed, v0);
    cob_sme_narrow_step(v0, b, ldb, width, 0, depth, bands);
    if (packed) svst1_f32_x4(svptrue_c32(), packed + 64, v1);
    cob_sme_narrow_step(v1, b, ldb, width, 4, depth, bands);
    if (packed) svst1_f32_x4(svptrue_c32(), packed + 128, v2);
    cob_sme_narrow_step(v2, b, ldb, width, 8, depth, bands);
    if (packed) svst1_f32_x4(svptrue_c32(), packed + 192, v3);
    cob_sme_narrow_step(v3, b, ldb, width, 12, depth, bands);
}
#undef COB_COLUMNS

/* Use the transposed vectors twice. The first 64 output columns
   consume them immediately. The rest read the saved copy. Rounding
   the final group up to 16 still fits in the 512-deep buffer. */
COB_SME_INLINE void cob_sme_pack_short_first(size_t m, size_t depth, const float *a, size_t lda,
                                             const float *b, size_t ldb,
                                             float *packed) __arm_streaming __arm_inout("za")
{
    svzero_za();
    size_t p = 0;
    for (; p + 16 <= depth; p += 16)
        cob_sme_narrow_block(a + p, lda, b + p * ldb, ldb, m, 64, 16, 4, packed + p * 16);
    if (p < depth)
        cob_sme_narrow_block(a + p, lda, b + p * ldb, ldb, m, 64, depth - p, 4, packed + p * 16);
}

COB_SME_INLINE void cob_sme_reduce_narrow(float *c, size_t ldc, size_t height, size_t width,
                                          bool pair, bool add) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t low = svwhilelt_b32_u64(0, width), high = svwhilelt_b32_u64(16, width);
    for (size_t r = 0; r < height; ++r) {
        float *row = c + r * ldc;
#define COB_READ(i) svread_hor_za32_f32_m(svdup_f32(0), all, i, r)
        svfloat32_t lo = svadd_f32_x(all, COB_READ(0), COB_READ(2));
        svfloat32_t hi = svadd_f32_x(all, COB_READ(1), COB_READ(3));
#undef COB_READ
        if (!pair) lo = svadd_f32_x(all, lo, hi);
        if (add) lo = svadd_f32_x(all, lo, svld1_f32(low, row));
        svst1_f32(low, row, lo);
        if (pair) {
            if (add) hi = svadd_f32_x(all, hi, svld1_f32(high, row + 16));
            svst1_f32(high, row + 16, hi);
        }
    }
}

COB_SME_INLINE void cob_sme_narrow_tile(const float *a, size_t lda, const float *b, size_t ldb,
                                        float *c, size_t ldc, size_t height, size_t width,
                                        size_t depth, unsigned bands,
                                        bool add) __arm_streaming __arm_inout("za")
{
    svzero_za();
    size_t p = 0;
    for (; p + 16 <= depth; p += 16) {
        if (bands >= 2 && depth >= 512 && p + 64 < depth)
            for (size_t r = 0; r < height; ++r)
                __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(a + r * lda + p + 64));
        if (height == 16)
            cob_sme_narrow_block(a + p, lda, b + p * ldb, ldb, 16, width, 16, bands, NULL);
        else
            cob_sme_narrow_block(a + p, lda, b + p * ldb, ldb, height, width, 16, bands, NULL);
    }
    if (p < depth)
        cob_sme_narrow_block(a + p, lda, b + p * ldb, ldb, height, width, depth - p, bands, NULL);
    if (bands >= 3)
        cob_sme_write_short_c((int)height, (int)width, c, (int)ldc, !add);
    else
        cob_sme_reduce_narrow(c, ldc, height, width, bands == 2, add);
}

__arm_locally_streaming __arm_new("za") static int cob_sme_narrow(size_t m, size_t n, size_t k,
                                                                  const float *a, size_t lda,
                                                                  const float *b, size_t ldb,
                                                                  float *c, size_t ldc,
                                                                  size_t max_depth)
{
    if (svcntsw() != 16 || n > 64) return 0;
    const size_t kc = min_size(2048, max_depth);
    for (size_t t = 0; t < k; t += kc) {
        size_t depth = min_size(kc, k - t);
        for (size_t i = 0; i < m; i += 16) {
            size_t height = min_size(16, m - i);
            const float *left = a + i * lda + t;
            const float *right = b + t * ldb;
            float *out = c + i * ldc;
            if (n <= 16)
                cob_sme_narrow_tile(left, lda, right, ldb, out, ldc, height, n, depth, 1, t != 0);
            else if (n <= 32)
                cob_sme_narrow_tile(left, lda, right, ldb, out, ldc, height, n, depth, 2, t != 0);
            else if (n <= 48)
                cob_sme_narrow_tile(left, lda, right, ldb, out, ldc, height, n, depth, 3, t != 0);
            else
                cob_sme_narrow_tile(left, lda, right, ldb, out, ldc, height, n, depth, 4, t != 0);
        }
    }
    return 1;
}

/* At most four rows fit with four independent sums per output.
   Broadcast a group of four coefficients of A over up to 64 columns
   of B. Give each coefficient its own bank, including in the tail. */
COB_SME_INLINE void cob_sme_banked_rows(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                        const float *b, size_t ldb, float *c, size_t ldc,
                                        size_t depth) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t live = svwhilelt_c32_u64(0, n, 4);
    for (size_t t = 0; t < k; t += depth) {
        const size_t end = min_size(k, t + depth);
        svzero_za();
        size_t p = t;
#pragma clang loop unroll(disable)
        for (; p + 4 <= end; p += 4) {
            const svfloat32_t x0 = svld1rq_f32(all, a + p);
            const svfloat32_t x1 = m >= 2 ? svld1rq_f32(all, a + lda + p) : x0;
            const svfloat32_t x2 = m >= 3 ? svld1rq_f32(all, a + 2 * lda + p) : x0;
            const svfloat32_t x3 = m >= 4 ? svld1rq_f32(all, a + 3 * lda + p) : x0;
#define COB_SME_BANK(q)                                                                            \
    do {                                                                                           \
        const svfloat32x4_t y = svld1_f32_x4(live, b + (p + q) * ldb);                             \
        svmla_lane_za32_f32_vg1x4(q, y, x0, q);                                                    \
        if (m >= 2) svmla_lane_za32_f32_vg1x4(4 + q, y, x1, q);                                    \
        if (m >= 3) svmla_lane_za32_f32_vg1x4(8 + q, y, x2, q);                                    \
        if (m >= 4) svmla_lane_za32_f32_vg1x4(12 + q, y, x3, q);                                   \
    } while (0)
            COB_SME_BANK(0);
            COB_SME_BANK(1);
            COB_SME_BANK(2);
            COB_SME_BANK(3);
#undef COB_SME_BANK
        }
        for (size_t u = p; u < end; ++u) {
            const svfloat32x4_t y = svld1_f32_x4(live, b + u * ldb);
            for (size_t i = 0; i < m; ++i)
                svmla_single_za32_f32_vg1x4(4 * i + u - p, y, svdup_n_f32(a[i * lda + u]));
        }
        for (size_t i = 0; i < m; ++i) {
            const uint32_t first = 4 * i;
            svadd_za32_f32_vg1x4(first, svread_za32_f32_vg1x4(first + 2));
            svadd_za32_f32_vg1x4(first + 1, svread_za32_f32_vg1x4(first + 3));
        }
        for (size_t i = 0; i < m; ++i) {
            const uint32_t first = 4 * i;
            float *out = c + i * ldc;
            svadd_za32_f32_vg1x4(first, svread_za32_f32_vg1x4(first + 1));
            if (t) svadd_za32_f32_vg1x4(first, svld1_f32_x4(live, out));
            svst1_f32_x4(live, out, svread_za32_f32_vg1x4(first));
        }
    }
}

__attribute__((visibility("hidden"))) __arm_locally_streaming __arm_new("za") int
cob_sme_vector_strip(size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b,
                     size_t ldb, float *c, size_t ldc, size_t depth)
{
    if (svcntsw() != 16) return 0;
    if (m == 2)
        cob_sme_banked_rows(2, n, k, a, lda, b, ldb, c, ldc, depth);
    else if (m == 3)
        cob_sme_banked_rows(3, n, k, a, lda, b, ldb, c, ldc, depth);
    else
        cob_sme_banked_rows(4, n, k, a, lda, b, ldb, c, ldc, depth);
    return 1;
}

/* The last strip of a wider product can reuse its packed A. Split
   the depth across ZA tiles rather than spending all four on columns
   that would be discarded at the store. */
COB_SME_INLINE void cob_sme_last_strip(size_t k, const float *ap, const float *b, size_t ldb,
                                       float *c, size_t ldc, size_t height, size_t width,
                                       unsigned bands, bool add) __arm_streaming __arm_inout("za")
{
    /* Full groups can load all four columns of A and issue all four
       steps. Only the last one to three depth positions need masks. */
    const size_t bulk = k / 4 * 4;
    for (size_t p = 0; p < bulk; p += 4)
        cob_sme_narrow_step(svld1_f32_x4(svptrue_c32(), ap + p * 16), b + p * ldb, ldb, width, 0,
                            4, bands);
    if (bulk < k) {
        const svcount_t live = svwhilelt_c32_u64(0, (k - bulk) * 16, 4);
        cob_sme_narrow_step(svld1_f32_x4(live, ap + bulk * 16), b, ldb, width, bulk, k, bands);
    }
    cob_sme_reduce_narrow(c, ldc, height, width, bands == 2, add);
}

/* The packed B panel has a fixed stride and valid padding. Use the
   spare tiles for independent partial sums on the last 1..32 columns. */
__attribute__((noinline)) static void
cob_sme_packed_strip(const float *ap, const float *bp, size_t depth, float *c, size_t ldc,
                     size_t rows, size_t cols, bool first) __arm_streaming __arm_inout("za")
{
    if (cols <= 16)
        cob_sme_last_strip(depth, ap, bp, 64, c, ldc, rows, cols, 1, !first);
    else
        cob_sme_last_strip(depth, ap, bp, 64, c, ldc, rows, cols, 2, !first);
}

/* The first pair of 64-column tiles splits the pack for the next chunk
   of A. Each tile computes 32 depth steps per 16 transposed columns. */
COB_SME_INLINE void cob_sme_advance_a_sum(const float *ap, const float *bp, size_t depth,
                                          const float *a, size_t lda, float *next, bool second,
                                          ptrdiff_t delta,
                                          int sign) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
    const size_t bulk = depth / 32 * 32;
    const size_t start = second ? bulk / 2 : 0;
    for (size_t d = 0; d < bulk; d += 32) {
        size_t off = start + d / 2;
        if (depth > 192 && off + 64 < depth)
            for (size_t r = 0; r < 16; ++r) {
                const float *ahead = a + r * lda + off + 64;
                __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead));
                if (sign) __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead + delta));
            }
        cob_sme_transpose_sum(16, next + off * 16, a + off, lda, svptrue_b32(), delta, sign);
#pragma clang loop unroll_count(2)
        for (size_t q = d; q < d + 32; q += 4)
            cob_sme_dot4(svld1_f32_x4(all, ap + q * 16), bp + q * 64);
    }
    if (bulk < depth) {
        if (!second)
            for (size_t d = bulk; d < depth; d += 16)
                cob_sme_transpose_sum(16, next + d * 16, a + d, lda, svwhilelt_b32_u64(d, depth),
                                      delta, sign);
        micro_kernel_1x4(ap + bulk * 16, bp + bulk * 64, depth - bulk);
    }
}

COB_SME_INLINE void cob_sme_advance_a(const float *ap, const float *bp, size_t depth,
                                      const float *a, size_t lda, float *next,
                                      bool second) __arm_streaming __arm_inout("za")
{
    cob_sme_advance_a_sum(ap, bp, depth, a, lda, next, second, 0, 0);
}

/* For a single 64-column panel the four row tiles divide its depth
   evenly. The last panel can be narrower, so predicate each row of B. */
COB_SME_INLINE void cob_sme_advance_one(const float *ap, const float *bp, const float *src,
                                        size_t ldb, float *dst, size_t count,
                                        size_t width) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
    const svcount_t live = width == 64 ? all : svwhilelt_c32_u64(0, width, 4);
#pragma clang loop unroll_count(2)
    for (size_t p = 0; p < count; ++p) {
        if (p + 8 < count) {
            const float *ahead = src + (p + 8) * ldb;
            __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead));
            if (width > 32) __asm__ volatile("prfm pldl2keep, [%0, #128]" ::"r"(ahead));
        }
        svfloat32x4_t next = svld1_f32_x4(live, src + p * ldb);
        cob_sme_dot4(svld1_f32_x4(all, ap + p * 4 * 16), bp + p * 4 * 64);
        svst1_f32_x4(all, dst + p * 64, next);
    }
}

/* Over three row tiles, each twelve depth steps of the product
   can cover four input rows of the next 64-column panel. */
COB_SME_INLINE void cob_sme_advance_three(const float *ap, const float *bp, const float *src,
                                          size_t ldb, float *dst, size_t count,
                                          size_t width) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
    const svcount_t live = width == 64 ? all : svwhilelt_c32_u64(0, width, 4);
#pragma clang loop unroll_count(2)
    for (size_t p = 0; p < count; p += 4) {
        if (p + 11 < count) {
#pragma clang loop unroll(full)
            for (size_t t = 0; t < 4; t++) {
                const float *ahead = src + (p + t + 8) * ldb;
                __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead));
                if (width > 32) __asm__ volatile("prfm pldl2keep, [%0, #128]" ::"r"(ahead));
            }
        }
        svfloat32x4_t y = svld1_f32_x4(live, src + p * ldb);
#pragma clang loop unroll(full)
        for (size_t t = 0; t < 3; t++) {
            const svfloat32x4_t next = svld1_f32_x4(live, src + (p + t + 1) * ldb);
            const size_t q = p * 3 + t * 4;
            cob_sme_dot4(svld1_f32_x4(all, ap + q * 16), bp + q * 64);
            svst1_f32_x4(all, dst + (p + t) * 64, y);
            y = next;
        }
        svst1_f32_x4(all, dst + (p + 3) * 64, y);
    }
}

/* Two adjacent panels let us copy a whole row of the incoming group
   with two loads. Three row tiles use two copies per twelve depth
   steps. Four row tiles use one copy per eight steps. */
COB_SME_INLINE void cob_sme_advance_two(const float *ap, const float *bp, const float *src,
                                        size_t ldb, float *dst, size_t count, size_t panel,
                                        size_t rate) __arm_streaming __arm_inout("za")
{
    const svcount_t all = svptrue_c32();
#pragma clang loop unroll_count(2)
    for (size_t p = 0; p < count; p += rate == 3 ? 2 : 1) {
        if (p + 6 < count) {
            for (size_t r = 0; r < (rate == 3 ? 2 : 1); ++r) {
                const float *ahead = src + (p + 6 + r) * ldb;
                for (size_t q = 0; q < 128; q += 32)
                    __asm__ volatile("prfm pldl2keep, [%0]" ::"r"(ahead + q));
            }
        }
        const size_t step = p * rate * 2;
        const float *in = src + p * ldb;
        svfloat32x4_t low = svld1_f32_x4(all, in);
        svfloat32x4_t high = svld1_f32_x4(all, in + 64);
        cob_sme_dot4(svld1_f32_x4(all, ap + step * 16), bp + step * 64);
        svst1_f32_x4(all, dst + p * 64, low);
        cob_sme_dot4(svld1_f32_x4(all, ap + (step + 4) * 16), bp + (step + 4) * 64);
        svst1_f32_x4(all, dst + panel + p * 64, high);
        if (rate == 3) {
            low = svld1_f32_x4(all, in + ldb);
            high = svld1_f32_x4(all, in + ldb + 64);
            svst1_f32_x4(all, dst + (p + 1) * 64, low);
            cob_sme_dot4(svld1_f32_x4(all, ap + (step + 8) * 16), bp + (step + 8) * 64);
            svst1_f32_x4(all, dst + panel + (p + 1) * 64, high);
        }
    }
}

/* With one to three rows left over, read B directly for those rows
   and leave a multiple of 16 for the outer-product tiles. */
COB_SME_INLINE size_t cob_sme_bottom(size_t m, size_t n, size_t depth, const float *left, int lda,
                                     const float *right, int ldb, float *c,
                                     int ldc) __arm_streaming __arm_inout("za")
{
    const size_t extra = m % 16;
    m -= extra;
    const float *edge = left + m * lda;
    float *out = c + m * ldc;
    if (extra == 1)
        cob_sme_vector_row((int)n, (int)depth, edge, lda, right, ldb, out, ldc, 0);
    else if (extra == 2)
        cob_sme_vector_rows(2, (int)n, (int)depth, edge, lda, right, ldb, out, ldc, 0);
    else
        cob_sme_vector_rows(3, (int)n, (int)depth, edge, lda, right, ldb, out, ldc, 0);
    return m;
}

/* The first 128 columns can also prepare A. Use both empty B
   buffers for that pair. The first 16 rows pack B as they multiply,
   then each subsequent tile pair transposes the next 16 rows of A. */
COB_SME_INLINE void cob_sme_first_pair(size_t m, size_t depth, const float *a, size_t lda,
                                       const float *b, size_t ldb, float *c, size_t ldc, float *ap,
                                       float *bp, size_t kc, bool stream, bool first,
                                       float *scratch) __arm_streaming __arm_inout("za")
{
    pack_A_block(a, lda, 0, 32, 0, depth, kc, ap, scratch);
    for (size_t row = 0; row < m; row += 16) {
        const size_t height = min_size(16, m - row);
        float *left = ap + row * kc;
        if (height < 16)
            cob_sme_pack_short_a((int)height, (int)depth, a + row * lda, (int)lda, left);
        for (size_t j = 0; j < 128; j += 64) {
            float *right = bp + j * kc;
            if (!row)
                cob_wide_first((int)depth, left, b + j, (int)ldb, svptrue_c32(), right, true);
            else {
                svzero_za();
                if (m - row >= 32)
                    cob_sme_advance_a(left, right, depth, a + (row + 16) * lda, lda, left + 16 * kc,
                                      j != 0);
                else
                    micro_kernel_1x4(left, right, depth);
            }
            cob_sme_finish_tile(c + row * ldc + j, ldc, height, 64, first, stream);
        }
    }
}

__arm_locally_streaming __arm_new("za") static int cob_sme_stream(
    size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b, size_t ldb, float *c,
    size_t ldc, float *ap, float *buffer, size_t kc, size_t group, size_t rate, bool both)
{
    if (svcntsw() != 16) return 0;
    _Alignas(64) float scratch[16 * 64];
    /* Keep all rows when they are needed for next-slab preparation.
       At least four full row tiles must remain to pack the next B. */
    if (!both && group == 64 && m >= 65 && m % 16 && m % 16 <= 3 && n * k <= 3 * 1024 * 1024)
        m = cob_sme_bottom(m, n, k, a, (int)lda, b, (int)ldb, c, (int)ldc);
    const size_t panel = 64 * kc, bands = (m + 15) / 16;
    float *bp = buffer, *next = buffer + group * kc;
    float *later = both ? ap + bands * 16 * kc : ap;
    const size_t mc = m >= 2048 ? 256 : (m > 512 ? 64 : m);
    const size_t full = group == 64 ? n : n / group * group;
    bool ready = false, prepared = false;
    for (size_t t = 0; t < k; t += kc) {
        const size_t depth = min_size(kc, k - t);
        /* Rate tiles in each 64-column strip pack B. Use any spare
           tiles to transpose full 16-row panels of the next A slab,
           two tiles per panel. A trailing row group is handled here. */
        const bool prepare = both && k - t >= 2 * kc;
        size_t job = 0;
        /* Only the first slab starts with both B buffers empty and
           in their original order. Do not consume any strips needed
           for packing the next A slab. */
        const bool begin = !t && group == 64 && m >= 49 && n >= 256 && !prepare;
        if (begin)
            cob_sme_first_pair(m, depth, a, lda, b, ldb, c, ldc, ap, buffer, kc,
                               k <= kc && k <= 1024, true, scratch);
        else if (!prepared)
            pack_A_block(a, lda, 0, m, t, depth, kc, ap, scratch);
        else if (m % 16)
            pack_A_block(a, lda, m - m % 16, m % 16, t, depth, kc, ap + (m / 16 * 16) * kc,
                         scratch);
        const size_t span = group == 64 ? (rate == 3 ? (depth / 12) * 4 : depth / 4)
                                        : depth / (4 * rate) * (256 / group);
        const size_t copied = span * rate * (group / 64);

        for (size_t col = begin ? 128 : 0; col < n; col += group) {
            const size_t width = min_size(group, n - col);
            const float *src = b + t * ldb + col;
            const float *future = NULL;
            size_t extent = group;
            if (col < full) {
                if (!ready) cob_sme_pack_columns(src, ldb, depth, width, bp, panel);
                if (col + group < full) {
                    future = src + group;
                    extent = min_size(group, n - col - group);
                } else if (k - t >= 2 * kc)
                    future = b + (t + kc) * ldb;
                ready = future != NULL;
            } else {
                /* A partial group uses the spare buffer. The first block
                   of the next depth slice may already be waiting in bp. */
                cob_sme_pack_columns(src, ldb, depth, width, next, panel);
            }
            float *active = col < full ? bp : next;
            if (future && copied < depth)
                cob_sme_pack_columns(future + copied * ldb, ldb, depth - copied, extent,
                                     next + copied * 64, panel);

            for (size_t row = 0; row < m; row += mc) {
                for (size_t j = 0; j < width; j += 64) {
                    float *right = active + j * kc;
                    const size_t w = min_size(64, width - j);
                    for (size_t i = row; i < min_size(m, row + mc); i += 16) {
                        float *left = ap + i * kc;
                        float *out = c + i * ldc + col + j;
                        if (t && i + 32 <= m && w == 64) prefetch_c_tile(out + 16 * ldc, ldc);
                        svzero_za();
                        if (future && i < rate * 16) {
                            const size_t offset = (j / 64 * rate + i / 16) * span;
                            const float *in = future + offset * ldb;
                            float *dest = next + offset * 64;
                            if (group == 64) {
                                if (rate == 3)
                                    cob_sme_advance_three(left, right, in, ldb, dest, span, extent);
                                else
                                    cob_sme_advance_one(left, right, in, ldb, dest, span, extent);
                            } else if (group == 128) {
                                if (rate == 3)
                                    cob_sme_advance_two(left, right, in, ldb, dest, span, panel, 3);
                                else
                                    cob_sme_advance_two(left, right, in, ldb, dest, span, panel, 4);
                            } else if (rate == 2)
                                cob_sme_advance(left, right, depth, in, ldb, dest, panel, 2);
                            else if (rate == 4)
                                cob_sme_advance(left, right, depth, in, ldb, dest, panel, 4);
                            else
                                cob_sme_advance(left, right, depth, in, ldb, dest, panel, 8);
                            if (copied < depth)
                                micro_kernel_1x4(left + copied * 16, right + copied * 64,
                                                 depth - copied);
                        } else if (prepare && job < 2 * (m / 16)) {
                            const size_t start = (job / 2) * 16;
                            cob_sme_advance_a(left, right, depth, a + start * lda + t + kc, lda,
                                              later + start * kc, job % 2);
                            ++job;
                        } else if (w <= 32) {
                            cob_sme_packed_strip(left, right, depth, out, ldc, min_size(16, m - i),
                                                 w, t == 0);
                            continue;
                        } else {
                            micro_kernel_1x4(left, right, depth);
                        }
                        cob_sme_finish_tile(out, ldc, min_size(16, m - i), w, t == 0,
                                            k <= kc && k <= 1024);
                    }
                }
            }
            if (col < full) {
                float *tmp = bp;
                bp = next;
                next = tmp;
            }
        }
        prepared = prepare;
        if (prepare) {
            float *swap = ap;
            ap = later;
            later = swap;
        }
    }
    return 1;
}

static int cob_sme_stream_columns(int m, int n, int k, const float *a, int lda, const float *b,
                                  int ldb, float *c, int ldc, size_t max_depth)
{
    const size_t group = cob_sme_strip_width(m, n, k);
    const size_t rate = group < 256 ? (m <= 48 ? 3 : 4) : (m > 112 ? 8 : (m > 48 ? 4 : 2));
    const bool medium = cob_sme_mid_panel(m, n, k);
    size_t target;
    if (medium)
        target = 2048;
    else if (group < 256)
        target = group == 64 && rate == 3 ? 1536 : 1024;
    else
        target = m <= 64 ? 512 : (m <= 512 ? 1024 : 2048);
    const size_t limit = min_size(target, max_depth);
    const size_t parts = medium || m > 512 ? ((size_t)k + limit - 1) / limit : 1;
    const size_t kc = min_size(limit, ((size_t)k + 64 * parts - 1) / (64 * parts) * 64);
    const size_t bands = ((size_t)m + 15) / 16;
    const size_t strips = group == 64 ? ((size_t)n + 63) / 64 : (size_t)n / group * (group / 64);
    /* A second slab pays for itself only if the tile schedule can
       finish every full row and another entire depth slab remains. */
    const bool both = m <= 512 && (size_t)k >= 2 * kc && bands > rate &&
                      strips * (bands - rate) >= 2 * ((size_t)m / 16);
    const size_t a_size = bands * 16 * kc * (both ? 2 : 1);
    float *workspace = aligned_alloc(128, (a_size + 2 * group * kc) * sizeof(float));
    if (!workspace) return 0;
    int ok = cob_sme_stream(m, n, k, a, lda, b, ldb, c, ldc, workspace, workspace + a_size, kc,
                            group, rate, both);
    free(workspace);
    return ok;
}

/* Work from right to left so the last tile is full width. As it
   consumes each group of 16 depth values, overwrite just that group
   with up to 16 new rows of A. Only one 48 KiB panel is needed. */
COB_SME_INLINE void cob_sme_direct_next(size_t height, size_t k, float *ap, const float *b, int ldb,
                                        const float *a, int lda) __arm_streaming __arm_inout("za")
{
    size_t p = 0;
    for (; p + 16 <= k; p += 16) {
        cob_sme_short_k_tile(16, ap + p * 16, b + p * ldb, ldb, svptrue_c32());
        cob_sme_transpose_sum(height, ap + p * 16, a + p, lda, svptrue_b32(), 0, 0);
    }
    if (p < k) {
        const svbool_t live = svwhilelt_b32_u64(p, k);
        cob_sme_short_k_tile((int)(k - p), ap + p * 16, b + p * ldb, ldb, svptrue_c32());
        cob_sme_transpose_sum(height, ap + p * 16, a + p, lda, live, 0, 0);
    }
}

__arm_locally_streaming __arm_new("za") static int cob_sme_direct_rows(
    size_t m, size_t n, size_t depth, const float *left, int lda, const float *right, int ldb,
    float *c, int ldc, size_t max_depth)
{
    if (svcntsw() != 16 || m < 16 || n < 64) return 0;
    /* A single panel, reused in-place, leaves stack space for the caller. */
    enum { panel_depth = 768 };
    const size_t limit = min_size(panel_depth, max_depth);
    const size_t parts = (depth + limit - 1) / limit;
    const size_t kc = ((depth + parts * 16 - 1) / (parts * 16)) * 16;
    _Alignas(128) float ap[16 * panel_depth];
    /* Reuse the indexed-vector kernel on a short bottom edge. Computing
       three extra rows this way is cheaper than an almost empty 16-row
       tile while B is small enough to read a second time. */
    const size_t extra = m % 16;
    if (extra && extra <= 3 && n >= 128 && (depth <= 1152 || cob_sme_direct_panel(m, n, depth))) {
        m = cob_sme_bottom(m, n, depth, left, lda, right, ldb, c, ldc);
    }
    for (size_t t = 0; t < depth; t += kc) {
        const float *a = left + t, *b = right + t * ldb;
        const size_t k = min_size(kc, depth - t);
        const svcount_t all = svptrue_c32();
        for (size_t i = 0; i < m; i += 16) {
            const size_t height = min_size(16, m - i);
            if (!i)
                for (size_t p = 0; p < k; p += 16)
                    cob_sme_transpose(ap + p * 16, a + p, lda, svwhilelt_b32_u64(p, k));
            for (size_t tiles = (n + 63) / 64; tiles > 0; --tiles) {
                const size_t j = (tiles - 1) * 64;
                const size_t width = min_size(64, n - j);
                const svcount_t live = width == 64 ? all : svwhilelt_c32_u64(0, width, 4);
                float *out = c + i * ldc + j;
                svzero_za();
                if (width <= 32) {
                    if (width <= 16)
                        cob_sme_last_strip(k, ap, b + j, ldb, out, ldc, height, width, 1, t != 0);
                    else
                        cob_sme_last_strip(k, ap, b + j, ldb, out, ldc, height, width, 2, t != 0);
                    continue;
                }
                if (j == 0 && m - i >= 32)
                    cob_sme_direct_next(16, k, ap, b, ldb, a + (i + 16) * lda, lda);
                else if (j == 0 && m - i > 16)
                    cob_sme_direct_next(m - i - 16, k, ap, b, ldb, a + (i + 16) * lda, lda);
                else
                    cob_sme_short_k_tile((int)k, ap, b + j, ldb, live);
                cob_sme_finish_tile(out, ldc, height, width, t == 0, depth <= kc);
            }
        }
    }
    return 1;
}

/* Use four tiles at the start of a resident stripe to hide most
   of the cost of packing B. The last two tiles can already transpose
   the next 16 rows into the space at the front of A. */
COB_SME_INLINE void cob_sme_first_rows(size_t n, size_t k, const float *a, size_t lda,
                                       const float *b, size_t ldb, float *c, size_t ldc, float *ap,
                                       float *bp, size_t kc, bool first, bool stream,
                                       bool split_edge) __arm_streaming __arm_inout("za")
{
    _Alignas(64) float scratch[16 * 64];
    cob_sme_first_pair(64, k, a, lda, b, ldb, c, ldc, ap, bp, kc, stream, first, scratch);
    for (size_t j = 128; j < n; j += 64) {
        const size_t width = min_size(n - j, 64);
        const size_t future = n - j > 64 ? min_size(n - j - 64, 64) : 0;
        /* The third panel is still unpacked. Row 0 prepares it,
           leaving three tiles to prepare its successor. Subsequent
           panels can share that copy over all four tiles. */
        const size_t start = j == 128 ? 16 : 0;
        const size_t span = start ? k / 12 * 4 : k / 4;
        const size_t copied = start ? span * 3 : span * 4;
        float *active = bp + j * kc;
        if (start) {
            cob_wide_first((int)k, ap, b + j, (int)ldb, svptrue_c32(), active, true);
            cob_sme_finish_tile(c + j, ldc, 16, 64, first, stream);
        }
        if (future && copied < k)
            cob_sme_pack_columns(b + j + 64 + copied * ldb, ldb, k - copied, future,
                                 active + kc * 64 + copied * 64, 64 * kc);
        /* Keep the same four partial sums as the direct kernel on
           the short final strip. Since no full tile remains to pack
           the next 16 rows, transpose those rows here. */
        if (split_edge && width <= 2) {
            for (size_t row = 0; row < 64; row += 16) {
                svzero_za();
                cob_sme_last_strip(k, ap + row * kc, active, 64, c + row * ldc + j, ldc, 16, width,
                                   1, !first);
            }
            for (size_t p = 0; p < k; p += 16)
                cob_sme_transpose(ap + p * 16, a + 64 * lda + p, lda, svwhilelt_b32_u64(p, k));
            return;
        }
        for (size_t row = start; row < 64; row += 16) {
            float *left = ap + row * kc;
            svzero_za();
            if (future) {
                size_t t = ((row - start) / 16) * span;
                const float *source = b + j + 64 + t * ldb;
                float *next = active + 64 * kc + t * 64;
                if (start)
                    cob_sme_advance_three(left, active, source, ldb, next, span, future);
                else
                    cob_sme_advance_one(left, active, source, ldb, next, span, future);
                if (copied < k)
                    micro_kernel_1x4(left + copied * 16, active + copied * 64, k - copied);
            }
            /* On the final panel, recycle the space left by the
               first row tile to start alternating A buffers. */
            else if (row >= 32)
                cob_sme_advance_a(left, active, k, a + 64 * lda, lda, ap, row == 48);
            else
                micro_kernel_1x4(left, active, k);
            cob_sme_finish_tile(c + row * ldc + j, ldc, 16, width, first, stream);
        }
    }
}

/* Keep a slice of B in L2 and alternate two panels of A. The first
   two output tiles of each full row panel prepare the next panel. For
   short reductions the first output row panel also packs B. */
__arm_locally_streaming __arm_new("za") static int cob_sme_resident(
    size_t m, size_t n, size_t k, const float *a, size_t lda, const float *b, size_t ldb, float *c,
    size_t ldc, float *ap, size_t kc, bool first, bool stream, bool split_edge)
{
    if (svcntsw() != 16) return 0;
    const bool begin = m >= 80 && n >= 256 && k >= 192;
    const size_t initial = begin ? 64 : k <= 768 ? 16 : 0;
    float *bp = ap + (begin ? 64 : 32) * kc;
    if (begin) {
        cob_sme_first_rows(n, k, a, lda, b, ldb, c, ldc, ap, bp, kc, first, stream, split_edge);
    } else {
        for (size_t r = 0; r <= initial; r += 16)
            for (size_t p = 0; p < k; p += 16)
                cob_sme_transpose(ap + r * kc + p * 16, a + r * lda + p, lda,
                                  svwhilelt_b32_u64(p, k));
        if (!initial) {
            cob_sme_pack_columns(b, ldb, k, n, bp, 64 * kc);
        } else {
            for (size_t j = 0; j < n; j += 64) {
                const size_t width = min_size(64, n - j);
                if (width == 64) {
                    cob_wide_first((int)k, ap, b + j, (int)ldb, svptrue_c32(), bp + j * kc, true);
                    cob_sme_finish_tile(c + j, ldc, 16, width, first, stream);
                } else {
                    cob_wide_first((int)k, ap, b + j, (int)ldb, svwhilelt_c32_u64(0, width, 4),
                                   bp + j * kc, false);
                    cob_sme_write_short_c(16, (int)width, c + j, (int)ldc, first);
                }
            }
        }
    }
    for (size_t i = initial; i < m; i += 16) {
        float *left = ap + (i % 32) * kc;
        float *next = ap + (16 - i % 32) * kc;
        const size_t height = min_size(16, m - i);
        if (height < 16) cob_sme_pack_short_a((int)height, (int)k, a + i * lda, (int)lda, left);
        /* Walk a large B panel in opposite directions on alternate
           row tiles. Keep partial tiles last so the two full tiles that
           prepare A never displace a narrow output kernel. */
        const bool backwards = n % 64 == 0 && i % 32 != 0;
        for (size_t offset = 0; offset < n; offset += 64) {
            const size_t j = backwards ? (n - 1) / 64 * 64 - offset : offset;
            const size_t width = min_size(64, n - j);
            float *out = c + i * ldc + j;
            if (!first && i + 32 <= m && width == 64) prefetch_c_tile(out + 16 * ldc, ldc);
            svzero_za();
            if (m - i >= 32 && offset < 128)
                cob_sme_advance_a(left, bp + j * kc, k, a + (i + 16) * lda, lda, next, offset != 0);
            else if (width <= 32) {
                cob_sme_packed_strip(left, bp + j * kc, k, out, ldc, height, width, first);
                continue;
            } else
                micro_kernel_1x4(left, bp + j * kc, k);
            cob_sme_finish_tile(out, ldc, height, width, first, stream);
        }
    }
    return 1;
}

static int cob_sme_resident_b(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                              float *c, int ldc, size_t max_depth)
{
    /* Split long reductions evenly. Avoid a short final slab that
       would still require reading and writing the complete output. */
    const size_t parts = ((size_t)k + max_depth - 1) / max_depth;
    const size_t kc =
        parts == 1 ? ((size_t)k + 15) / 16 * 16 : ((size_t)k + 64 * parts - 1) / (64 * parts) * 64;
    /* Round each stripe up to whole tiles. Balance the widths instead
       of leaving a thin final stripe. At most 768 columns of a deep,
       wide product occupy up to 6 MiB, leaving room for the next row
       panels and the previous partial sums. */
    const size_t limit = k <= 192                                   ? 2048
                         : n > 1024 && k > 2048                     ? 768
                         : k <= 1536 || cob_sme_tall_panel(m, n, k) ? 1024
                                                                    : 512;
    const size_t stripes = ((size_t)n + limit - 1) / limit;
    const size_t nc = ((size_t)n + 64 * stripes - 1) / (64 * stripes) * 64;
    const size_t prefix = m >= 80 && nc >= 256 && kc >= 192 ? 64 : 32;
    float *workspace = aligned_alloc(128, (prefix + nc) * kc * sizeof(float));
    if (!workspace) return 0;
    const bool direct_edges = parts == 1 && cob_sme_near_stride(m, n, k, ldb);
    const int extra = m % 16;
    if (direct_edges && extra && extra <= 3) {
        /* Use the original slab lengths across the entire width,
           even when the packed interior needs several stripes. */
        m -= extra;
        if (!cob_sme_few_wide(extra, n, k, a + (size_t)m * lda, lda, b, ldb, c + (size_t)m * ldc,
                              ldc, 0)) {
            free(workspace);
            return 0;
        }
    }
    int ok = 1;
    for (size_t j = 0; j < (size_t)n;) {
        size_t width = min_size(nc, n - j);
        /* Leave at least two tiles for the final slice. */
        if (n - j > width && n - j < width + 128) width -= 128;
        for (size_t t = 0; t < (size_t)k; t += kc) {
            const size_t depth = min_size(kc, k - t);
            ok = cob_sme_resident(m, width, depth, a + t, lda, b + t * ldb + j, ldb, c + j, ldc,
                                  workspace, kc, t == 0, parts == 1 && k <= 1024, direct_edges);
            if (!ok) break;
        }
        if (!ok) break;
        j += width;
    }
    free(workspace);
    return ok;
}

/* Reuse one B block for all rows. Pack successive 64-row A blocks while
   computing their predecessors. The last full block can instead fill the
   spare B buffer for the next column or depth block. */
__arm_locally_streaming __arm_new("za") static int cob_sme_rows(size_t m, size_t n, size_t k,
                                                                const float *a, size_t lda,
                                                                const float *b, size_t ldb,
                                                                float *c, size_t ldc, float *ap,
                                                                float *bp, size_t kc, size_t nc)
{
    if (svcntsw() != 16) return 0;
    _Alignas(64) float scratch[16 * 64];
    float *next_a = ap + 64 * kc, *next_b = bp + nc * kc;
    bool ready = false;
    for (size_t t = 0; t < k; t += kc) {
        const size_t depth = min_size(kc, k - t);
        for (size_t col = 0; col < n; col += nc) {
            const size_t width = min_size(nc, n - col);
            if (!ready) cob_sme_pack_columns(b + t * ldb + col, ldb, depth, width, bp, 64 * kc);
            const float *future = NULL;
            if (m % 64 == 0 && nc % 256 == 0 && depth % 16 == 0) {
                if (n - col >= 2 * nc)
                    future = b + t * ldb + col + nc;
                else if (n - col == nc && k - t >= 2 * kc)
                    future = b + (t + kc) * ldb;
            }
            ready = future != NULL;
            for (size_t row = 0; row < m; row += 64) {
                const size_t height = min_size(64, m - row);
                if (row == 0 || height < 64 || width <= 64)
                    pack_A_block(a, lda, row, height, t, depth, kc, ap, scratch);
                const bool advance = m - row >= 128 && width > 64;
                for (size_t j = 0; j < width; j += 64) {
                    const size_t w = min_size(64, width - j);
                    float *right = bp + j * kc;
                    for (size_t i = 0; i < height; i += 16) {
                        float *out = c + (row + i) * ldc + col + j;
                        float *left = ap + i * kc;
                        if (t && i + 32 <= height && w == 64) prefetch_c_tile(out + 16 * ldc, ldc);
                        svzero_za();
                        if (advance && j < 128) {
                            cob_sme_advance_a(left, right, depth, a + (row + 64 + i) * lda + t, lda,
                                              next_a + i * kc, j != 0);
                        } else if (w <= 32) {
                            cob_sme_packed_strip(left, right, depth, out, ldc,
                                                 min_size(16, height - i), w, t == 0);
                            continue;
                        } else if (future && m - row == 64) {
                            size_t group = j / 256 * 256;
                            size_t skip = (j % 256 / 64 * 4 + i / 16) * (depth / 16);
                            cob_sme_advance(left, right, depth, future + group + skip * ldb, ldb,
                                            next_b + group * kc + skip * 64, 64 * kc, 4);
                        } else {
                            micro_kernel_1x4(left, right, depth);
                        }
                        cob_sme_finish_tile(out, ldc, min_size(16, height - i), w, t == 0,
                                            k <= kc && k <= 1024);
                    }
                }
                float *tmp = ap;
                ap = next_a;
                next_a = tmp;
            }
            float *tmp = bp;
            bp = next_b;
            next_b = tmp;
        }
    }
    return 1;
}

static int cob_sme_stream_rows(int m, int n, int k, const float *a, int lda, const float *b,
                               int ldb, float *c, int ldc, size_t max_depth)
{
    /* Keep both B buffers and the A panels in cache. Very wide products
       benefit from reading each A block fewer times. */
    const size_t width = n >= 4096 ? 1024 : 512;
    if (n > 512 && n < 4096) max_depth = min_size(max_depth, 1024);
    const size_t nc = min_size(width, ((size_t)n + 63) / 64 * 64);
    const size_t kc = min_size(max_depth, ((size_t)k + 63) / 64 * 64);
    float *workspace = aligned_alloc(128, (2 * 64 + 2 * nc) * kc * sizeof(float));
    if (!workspace) return 0;
    int ok =
        cob_sme_rows(m, n, k, a, lda, b, ldb, c, ldc, workspace, workspace + 2 * 64 * kc, kc, nc);
    free(workspace);
    return ok;
}
