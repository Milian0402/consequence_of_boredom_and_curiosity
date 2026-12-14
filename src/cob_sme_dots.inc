/* Dot products for the Apple streaming leaf. A full ZA holds 1024
   partial sums. The depth determines how many outputs share them. */
COB_SME_INLINE svfloat32_t cob_sme_add4(svfloat32x4_t group) __arm_streaming
{
    const svbool_t all = svptrue_b32();
    svfloat32_t lo = svadd_f32_x(all, svget4_f32(group, 0), svget4_f32(group, 1));
    svfloat32_t hi = svadd_f32_x(all, svget4_f32(group, 2), svget4_f32(group, 3));
    return svadd_f32_x(all, lo, hi);
}

/* Read the whole tile before reusing its physical rows as accumulators. */
#define COB_FOLD_COLUMNS(t)                                                                        \
    do {                                                                                           \
        svfloat32x4_t a = svread_ver_za32_f32_vg4(t, 0);                                           \
        svfloat32x4_t b = svread_ver_za32_f32_vg4(t, 4);                                           \
        svfloat32x4_t c = svread_ver_za32_f32_vg4(t, 8);                                           \
        svfloat32x4_t d = svread_ver_za32_f32_vg4(t, 12);                                          \
        svwrite_za32_f32_vg1x4(t, a);                                                              \
        svadd_za32_f32_vg1x4(t, b);                                                                \
        svadd_za32_f32_vg1x4(t, c);                                                                \
        svadd_za32_f32_vg1x4(t, d);                                                                \
    } while (0)

COB_SME_INLINE void cob_sme_finish_dots(int rows, float *c, int ldc,
                                        int first) __arm_streaming __arm_inout("za")
{
    if (rows >= 5 && ldc == 1) {
        /* ZA tile t contains rows t,t+4,t+8,t+12 in each 16-lane
           group. Read four consecutive columns at a time and fold
           them into four row vectors, reusing that same tile. */
        COB_FOLD_COLUMNS(0);
        COB_FOLD_COLUMNS(1);
        COB_FOLD_COLUMNS(2);
        COB_FOLD_COLUMNS(3);
        const svbool_t mask = svwhilelt_b32_s32(0, rows);
        const svfloat32_t v0 = cob_sme_add4(svread_za32_f32_vg1x4(0));
        const svfloat32_t v1 = cob_sme_add4(svread_za32_f32_vg1x4(1));
        const svfloat32_t v2 = cob_sme_add4(svread_za32_f32_vg1x4(2));
        const svfloat32_t v3 = cob_sme_add4(svread_za32_f32_vg1x4(3));
        /* Interleave the four tiles to restore row order. */
        svfloat32_t out = cob_sme_add4(svzip_f32_x4(svcreate4_f32(v0, v1, v2, v3)));
        if (!first) out = svadd_f32_x(mask, out, svld1_f32(mask, c));
        svst1_f32(mask, c, out);
        return;
    }
    const svbool_t lanes = svptrue_b32();
    for (int i = 0; i < rows; ++i) {
        const svfloat32x4_t result = svread_za32_f32_vg1x4(i);
        const svfloat32_t s01 = svadd_f32_x(lanes, svget4_f32(result, 0), svget4_f32(result, 1));
        const svfloat32_t s23 = svadd_f32_x(lanes, svget4_f32(result, 2), svget4_f32(result, 3));
        const float sum = svaddv_f32(lanes, svadd_f32_x(lanes, s01, s23));
        float *output = c + (size_t)i * ldc;
        *output = first ? sum : *output + sum;
    }
}

/* Four rows, each 64 values wide. Strided loads put the first 16 terms
   from the four rows in consecutive registers, then the next 16, etc.
   FMLA can then share one vector of B across four different rows of A.
   On M5 Max this instruction has twice the throughput of the form that
   uses a separate B vector for each A vector. Each quarter of the
   load adds to a different tile, wrapping after 1, 2 or 4 tiles. */
COB_SME_INLINE void cob_sme_four_rows(const float *a, size_t lda, svcount_t live, int base,
                                      int cols, svfloat32x4_t y0, svfloat32x4_t y1,
                                      svfloat32x4_t y2, svfloat32x4_t y3, int ahead,
                                      size_t remaining, int tiles,
                                      size_t remaining_rows) __arm_streaming __arm_inout("za")
{
    if (ahead && remaining > (size_t)ahead + 32) {
#pragma clang loop unroll(full)
        for (size_t row = 0; row < 4; ++row) {
            const float *next = a + (row < remaining_rows ? row : 0) * lda + ahead;
            __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" ::"r"(next));
        }
    }
#define COB_ROW(q) register svfloat32_t x##q __asm__("z" #q)
    COB_ROW(16);
    COB_ROW(17);
    COB_ROW(18);
    COB_ROW(19);
    COB_ROW(20);
    COB_ROW(21);
    COB_ROW(22);
    COB_ROW(23);
    COB_ROW(24);
    COB_ROW(25);
    COB_ROW(26);
    COB_ROW(27);
    COB_ROW(28);
    COB_ROW(29);
    COB_ROW(30);
    COB_ROW(31);
#undef COB_ROW
    /* A short final group repeats its first row in unused slots.
       The corresponding stores are masked after the reduction. */
    register svcount_t mask __asm__("p8") = live;
    __asm__ volatile(
        "ld1w {z16.s, z20.s, z24.s, z28.s}, pn8/z, [%16]\n\t"
        "ld1w {z17.s, z21.s, z25.s, z29.s}, pn8/z, [%16, %17, lsl #2]\n\t"
        "ld1w {z18.s, z22.s, z26.s, z30.s}, pn8/z, [%16, %18, lsl #2]\n\t"
        "ld1w {z19.s, z23.s, z27.s, z31.s}, pn8/z, [%16, %19, lsl #2]"
        : "=w"(x16), "=w"(x17), "=w"(x18), "=w"(x19), "=w"(x20), "=w"(x21), "=w"(x22), "=w"(x23),
          "=w"(x24), "=w"(x25), "=w"(x26), "=w"(x27), "=w"(x28), "=w"(x29), "=w"(x30), "=w"(x31)
        : "r"(a), "r"(remaining_rows > 1 ? lda : 0), "r"(remaining_rows > 2 ? 2 * lda : 0),
          "r"(remaining_rows > 3 ? 3 * lda : 0), "Upa"(mask)
        : "memory");
    const svfloat32x4_t x0 = svcreate4_f32(x16, x17, x18, x19);
    const svfloat32x4_t x1 = svcreate4_f32(x20, x21, x22, x23);
    const svfloat32x4_t x2 = svcreate4_f32(x24, x25, x26, x27);
    const svfloat32x4_t x3 = svcreate4_f32(x28, x29, x30, x31);
#define COB_DOT_COLUMN(j)                                                                          \
    do {                                                                                           \
        svmla_single_za32_f32_vg1x4(base + tiles * (j), x0, svget4_f32(y##j, 0));                  \
        svmla_single_za32_f32_vg1x4(base + tiles * (j) + (1 & (tiles - 1)), x1,                    \
                                    svget4_f32(y##j, 1));                                          \
        svmla_single_za32_f32_vg1x4(base + tiles * (j) + (2 & (tiles - 1)), x2,                    \
                                    svget4_f32(y##j, 2));                                          \
        svmla_single_za32_f32_vg1x4(base + tiles * (j) + (3 & (tiles - 1)), x3,                    \
                                    svget4_f32(y##j, 3));                                          \
    } while (0)
    COB_DOT_COLUMN(0);
    if (cols > 1) COB_DOT_COLUMN(1);
    if (cols > 2) COB_DOT_COLUMN(2);
    if (cols > 3) COB_DOT_COLUMN(3);
#undef COB_DOT_COLUMN
}

COB_SME_INLINE svfloat32_t cob_sme_row_order(svfloat32_t out) __arm_streaming
{
    /* Groups of four consecutive rows are interleaved by the sum. */
    _Alignas(64) static const uint32_t order[16] = {0, 4, 8,  12, 1, 5, 9,  13,
                                                    2, 6, 10, 14, 3, 7, 11, 15};
    return svtbl_f32(out, svld1_u32(svptrue_b32(), order));
}

/* The four tiles hold different terms of the same sixteen outputs.
   Fold each tile independently before combining pairs of tiles. */
COB_SME_INLINE void cob_sme_finish_group(int cols, float *c,
                                         int first) __arm_streaming __arm_inout("za")
{
    COB_FOLD_COLUMNS(0);
    COB_FOLD_COLUMNS(1);
    COB_FOLD_COLUMNS(2);
    COB_FOLD_COLUMNS(3);
    svadd_za32_f32_vg1x4(0, svread_za32_f32_vg1x4(1));
    svadd_za32_f32_vg1x4(2, svread_za32_f32_vg1x4(3));
    svadd_za32_f32_vg1x4(0, svread_za32_f32_vg1x4(2));
    const svbool_t live = svwhilelt_b32_s32(0, cols == 3 ? 12 : 16);
    svfloat32_t out = cob_sme_add4(svread_za32_f32_vg1x4(0));
    if (cols == 3) {
        /* Skip the unused fourth entry of each row. */
        _Alignas(64) static const uint32_t order[16] = {0,  1,  2,  4,  5, 6, 8, 9,
                                                        10, 12, 13, 14, 0, 0, 0, 0};
        out = svtbl_f32(out, svld1_u32(svptrue_b32(), order));
    }
    if (!first) out = svadd_f32_x(live, out, svld1_f32(live, c));
    svst1_f32(live, c, out);
}

/* Read up to four adjacent 64-term groups from each row. This avoids
   returning to the same cache set on every load at power-of-two strides. */
COB_SME_INLINE void cob_sme_column_chunk(size_t rows, int chunks, size_t depth, const float *a,
                                         size_t lda, const float *b, int ahead,
                                         int tiles) __arm_streaming __arm_inout("za")
{
    const svcount_t live = depth >= 64 ? svptrue_c32() : svwhilelt_c32_u64(0, depth, 4);
    const svfloat32x4_t y0 = svld1_f32_x4(live, b);
    const svfloat32x4_t y1 = chunks > 1 ? svld1_f32_x4(live, b + 64) : y0;
    const svfloat32x4_t y2 = chunks > 2 ? svld1_f32_x4(live, b + 128) : y0;
    const svfloat32x4_t y3 = chunks > 3 ? svld1_f32_x4(live, b + 192) : y0;
#pragma clang loop unroll_count(2)
    for (size_t i = 0; 4 * i < rows; ++i) {
        const float *left = a + 4 * i * lda;
        /* Four groups of four rows share one set of tiles. The next
           sixteen rows use the next tile set. */
        const int base = 4 * (i % 4) + (i / 4) * tiles;
#define COB_CHUNK(q)                                                                               \
    cob_sme_four_rows(left + (q) * 64, lda, live, base, 1, y##q, y##q, y##q, y##q, ahead,          \
                      depth - (q) * 64, tiles, rows - 4 * i)
        COB_CHUNK(0);
        if (chunks > 1) COB_CHUNK(1);
        if (chunks > 2) COB_CHUNK(2);
        if (chunks > 3) COB_CHUNK(3);
#undef COB_CHUNK
    }
}

COB_SME_INLINE void cob_sme_accumulate_rows(int rows, size_t k, const float *a, size_t lda,
                                            const float *b, int chunks, int ahead,
                                            int tiles) __arm_streaming __arm_inout("za")
{
    svzero_za();
    size_t p = 0;
#pragma clang loop unroll(disable)
    for (; k - p >= 64 * (size_t)chunks; p += 64 * chunks)
        cob_sme_column_chunk(rows, chunks, k - p, a + p, lda, b + p, ahead, tiles);
    if (chunks > 2 && k - p >= 128) {
        cob_sme_column_chunk(rows, 2, k - p, a + p, lda, b + p, ahead, tiles);
        p += 128;
    }
    for (; p < k; p += 64) cob_sme_column_chunk(rows, 1, k - p, a + p, lda, b + p, ahead, tiles);
    /* Each tile folds four columns at a time. Combine tile pairs
       before combining all four, avoiding a chain of 15 additions. */
    COB_FOLD_COLUMNS(0);
    COB_FOLD_COLUMNS(1);
    COB_FOLD_COLUMNS(2);
    COB_FOLD_COLUMNS(3);
    if (tiles >= 2) {
        svadd_za32_f32_vg1x4(0, svread_za32_f32_vg1x4(1));
        svadd_za32_f32_vg1x4(2, svread_za32_f32_vg1x4(3));
    }
    if (tiles == 4) svadd_za32_f32_vg1x4(0, svread_za32_f32_vg1x4(2));
}

COB_SME_INLINE void cob_sme_dot_rows(int rows, size_t k, const float *a, size_t lda, const float *b,
                                     float *c, int first, int chunks, int ahead,
                                     int tiles) __arm_streaming __arm_inout("za")
{
    cob_sme_accumulate_rows(rows, k, a, lda, b, chunks, ahead, tiles);
    if (tiles == 4) {
        svfloat32_t z = cob_sme_row_order(cob_sme_add4(svread_za32_f32_vg1x4(0)));
        const svbool_t all = svptrue_b32();
        if (!first) z = svadd_f32_x(all, z, svld1_f32(all, c));
        svst1_f32(all, c, z);
        return;
    }
    /* Short dots use one or two tiles per sixteen rows and
       always finish in one pass, so these stores overwrite C. */
#pragma clang loop unroll(full)
    for (int t = 0; t < 4; t += tiles) {
        svfloat32_t z = cob_sme_row_order(cob_sme_add4(svread_za32_f32_vg1x4(t)));
        const int row = 16 * (t / tiles);
        if (row < rows) svst1_f32(svwhilelt_b32_s32(row, rows), c + row, z);
    }
}

/* In streaming mode FCVT widens even lanes. Move the odd lanes
   into those positions before converting the other eight results. */
COB_SME_INLINE svfloat64_t cob_sme_widen(svfloat32_t x, int odd) __arm_streaming
{
    return svcvt_f64_f32_x(svptrue_b64(), odd ? svtrn2_f32(x, x) : x);
}

COB_SME_INLINE svfloat64_t cob_sme_fold_wide(svfloat32x4_t group, int odd) __arm_streaming
{
    const svbool_t all = svptrue_b64();
    const svfloat64_t lo = svadd_f64_x(all, cob_sme_widen(svget4_f32(group, 0), odd),
                                       cob_sme_widen(svget4_f32(group, 1), odd));
    const svfloat64_t hi = svadd_f64_x(all, cob_sme_widen(svget4_f32(group, 2), odd),
                                       cob_sme_widen(svget4_f32(group, 3), odd));
    return svadd_f64_x(all, lo, hi);
}

/* Keep four partial sums per row after the ZA folds. Widen them
   before adding them together, carry both halves in registers across
   slabs, and round once when writing the finished column. */
COB_SME_INLINE void cob_sme_long_rows(size_t rows, size_t k, const float *a, size_t lda,
                                      const float *b, float *c, size_t depth, int chunks,
                                      int ahead) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    svfloat64_t even = svdup_f64(0.), odd = even;
    for (size_t p = 0; p < k; p += depth) {
        cob_sme_accumulate_rows((int)rows, min_size(k - p, depth), a + p, lda, b + p, chunks, ahead,
                                4);
        const svfloat32x4_t group = svread_za32_f32_vg1x4(0);
        even = svadd_f64_x(all, even, cob_sme_fold_wide(group, 0));
        odd = svadd_f64_x(all, odd, cob_sme_fold_wide(group, 1));
    }
    const svfloat32_t out = svtrn1_f32(svcvt_f32_f64_x(all, even), svcvt_f32_f64_x(all, odd));
    svst1_f32(svwhilelt_b32_u64(0, rows), c, cob_sme_row_order(out));
}

__attribute__((visibility("hidden"))) __arm_new(
    "za") __arm_locally_streaming int cob_sme_long_column(size_t m, size_t k, const float *a,
                                                          size_t lda, const float *b, float *c,
                                                          size_t depth)
{
    if (svcntsw() != 16) return 0;
    size_t i = 0;
    if (m * k >= 3 * 1024 * 1024) {
        for (; i + 16 <= m; i += 16)
            cob_sme_long_rows(16, k, a + i * lda, lda, b, c + i, depth, 1, 128);
    } else {
        for (; i + 16 <= m; i += 16)
            cob_sme_long_rows(16, k, a + i * lda, lda, b, c + i, depth, 2, 0);
    }
    if (i < m) cob_sme_long_rows(m - i, k, a + i * lda, lda, b, c + i, depth, 2, 0);
    return 1;
}

/* One set of 16 lanes per output. Each of four ZA tiles holds
   one output column for sixteen rows. With two columns, the remaining
   tiles can serve the next sixteen rows in the same pass over B. */
COB_SME_INLINE void cob_sme_strip_dots(size_t rows, int cols, size_t depth, const float *a,
                                       size_t lda, const float *b, size_t pitch,
                                       float *c) __arm_streaming __arm_inout("za")
{
    svzero_za();
#pragma clang loop unroll(disable)
    for (size_t p = 0; p < depth; p += 64) {
        const svcount_t live = svwhilelt_c32_u64(p, depth, 4);
        const svfloat32x4_t y0 = svld1_f32_x4(live, b + p);
        const svfloat32x4_t y1 = svld1_f32_x4(live, b + pitch + p);
        const svfloat32x4_t y2 = cols >= 3 ? svld1_f32_x4(live, b + 2 * pitch + p) : y0;
        const svfloat32x4_t y3 = cols == 4 ? svld1_f32_x4(live, b + 3 * pitch + p) : y0;
#pragma clang loop unroll_count(1)
        for (size_t i = 0; 4 * i < rows; i++) {
            const int base = 4 * (i % 4) + 2 * (i / 4);
            cob_sme_four_rows(a + 4 * i * lda + p, lda, live, base, cols, y0, y1, y2, y3, 0,
                              depth - p, 1, rows - 4 * i);
        }
    }
    COB_FOLD_COLUMNS(0);
    COB_FOLD_COLUMNS(1);
    if (cols >= 3 || rows > 16) COB_FOLD_COLUMNS(2);
    if (cols == 4 || rows > 16) COB_FOLD_COLUMNS(3);
#define COB_COLUMN(T) cob_sme_row_order(cob_sme_add4(svread_za32_f32_vg1x4(T)))
    const svbool_t live = svwhilelt_b32_u64(0, rows);
    if (cols == 2) {
        svst2_f32(live, c, svcreate2_f32(COB_COLUMN(0), COB_COLUMN(1)));
        if (rows > 16)
            svst2_f32(svwhilelt_b32_u64(16, rows), c + 32,
                      svcreate2_f32(COB_COLUMN(2), COB_COLUMN(3)));
    } else if (cols == 3) {
        svst3_f32(live, c, svcreate3_f32(COB_COLUMN(0), COB_COLUMN(1), COB_COLUMN(2)));
    } else {
        svst4_f32(live, c,
                  svcreate4_f32(COB_COLUMN(0), COB_COLUMN(1), COB_COLUMN(2), COB_COLUMN(3)));
    }
#undef COB_COLUMN
}

#undef COB_FOLD_COLUMNS

COB_SME_INLINE void cob_sme_few_step(int cols, const float *a, size_t lda, const float *b, int kc,
                                     int count) __arm_streaming __arm_inout("za")
{
    const svcount_t live = count >= 64 ? svptrue_c32() : svwhilelt_c32_u64(0, count, 4);
    const svfloat32x4_t y0 = svld1_f32_x4(live, b);
    const svfloat32x4_t y1 = svld1_f32_x4(live, b + kc);
    const svfloat32x4_t y2 = cols >= 3 ? svld1_f32_x4(live, b + 2 * kc) : y0;
    const svfloat32x4_t y3 = cols >= 4 ? svld1_f32_x4(live, b + 3 * kc) : y0;
    if (cols == 2) {
        cob_sme_four_rows(a, 2 * lda, live, 0, 2, y0, y1, y2, y3, 192, count, 4, 4);
        cob_sme_four_rows(a + lda, 2 * lda, live, 8, 2, y0, y1, y2, y3, 192, count, 4, 4);
    } else {
        cob_sme_four_rows(a, lda, live, 0, cols, y0, y1, y2, y3, 192, count, 4, 4);
    }
}

COB_SME_INLINE void cob_sme_few_tile(int cols, int depth, const float *a, int lda, const float *b,
                                     int kc, float *c, int first) __arm_streaming __arm_inout("za")
{
    svzero_za();
    int p = 0;
#pragma clang loop unroll(disable)
    for (; depth - p >= 64; p += 64) cob_sme_few_step(cols, a + p, lda, b + p, kc, depth - p);
    if (p < depth) cob_sme_few_step(cols, a + p, lda, b + p, kc, depth - p);
    cob_sme_finish_group(cols, c, first);
}

/* Multiply a row-major A by one column of B. Each row owns a group of 64
   partial sums in ZA. All lanes contribute to the final dot product. */
COB_SME_INLINE void cob_sme_dot_tile(int rows, int k, const float *a, int lda, const float *b,
                                     float *c, int ldc, int first) __arm_streaming __arm_inout("za")
{
    const svcount_t full = svptrue_c32();
    svzero_za();
    int p = 0;
    for (; k - p >= 64; p += 64) {
        const svfloat32x4_t bv = svld1_f32_x4(full, b + p);
        for (int i = 0; i < rows; ++i) {
            const svfloat32x4_t av = svld1_f32_x4(full, a + (size_t)i * lda + p);
            svmla_za32_f32_vg1x4(i, av, bv);
        }
    }
    if (p < k) {
        const svcount_t tail = svwhilelt_c32_u64(p, k, 4);
        const svfloat32x4_t bv = svld1_f32_x4(tail, b + p);
        for (int i = 0; i < rows; ++i) {
            const svfloat32x4_t av = svld1_f32_x4(tail, a + (size_t)i * lda + p);
            svmla_za32_f32_vg1x4(i, av, bv);
        }
    }

    cob_sme_finish_dots(rows, c, ldc, first);
}

__arm_new("za") __arm_locally_streaming int cob_sgemm_sme_one_column(int m, int k, const float *a,
                                                                     int lda, const float *b,
                                                                     int ldb, float *c, int ldc)
{
    if (svcntsw() != 16) {
        return 0;
    }
    enum { panel = 2048, row_tile = 16 };
    _Alignas(64) float packed[panel];
    for (int p = 0; p < k;) {
        int count = k - p;
        const float *vector = b + (size_t)p * ldb;
        if (ldb != 1) {
            count = count < panel ? count : panel;
            for (int q = 0; q < count; ++q) {
                packed[q] = vector[(size_t)q * ldb];
            }
            vector = packed;
        }
        int i = 0;
        /* Short reductions can reuse B over more rows. Keep 16
           partials per result up to K=1088 or 32 up to K=1536.
           The 16-row path has 64, enough for K=2048 without
           inspecting inputs (see tools/apple-pairs/chains.py).
           Near multiples of 512 floats, read more adjacent values
           and visit fewer rows at once to avoid cache conflicts. */
        const int conflict = ((unsigned)lda + 31) % 512 < 63;
        /* Once A uses most of the cache, fetch the next lines while
           computing this group. Long rows need this a little earlier.
           The threshold depends on the panel we will read. */
        const size_t threshold = k <= 1536 ? 3072 : 2560;
        const int large = (size_t)m * count >= threshold * 1024;
        if (ldc == 1 && k <= 1536 && !large) {
            if (k <= 1088 && !conflict) {
                for (; m - i >= 64; i += 64)
                    cob_sme_dot_rows(64, count, a + (size_t)i * lda, lda, vector, c + i, 1, 2, 0,
                                     1);
                if (m - i >= 34) {
                    cob_sme_dot_rows(m - i, count, a + (size_t)i * lda, lda, vector, c + i, 1, 2, 0,
                                     1);
                    i = m;
                }
            }
            if (!conflict) {
                for (; m - i >= 32; i += 32)
                    cob_sme_dot_rows(32, count, a + (size_t)i * lda, lda, vector, c + i, 1, 2, 0,
                                     2);
            } else {
                for (; m - i >= 32; i += 32)
                    cob_sme_dot_rows(32, count, a + (size_t)i * lda, lda, vector, c + i, 1, 4, 0,
                                     2);
            }
            /* A full block of sixteen plus one dot is cheaper than
               masking a whole second tile for that last dot. */
            if (m - i >= 8 && (m - i) % 16 >= 2) {
                cob_sme_dot_rows(m - i, count, a + (size_t)i * lda, lda, vector, c + i, 1, 2, 0, 2);
                i = m;
            }
        }
        if (ldc == 1 && large && conflict) {
            for (; m - i >= row_tile; i += row_tile)
                cob_sme_dot_rows(16, count, a + (size_t)i * lda + p, lda, vector, c + i, p == 0, 4,
                                 192, 4);
        } else if (ldc == 1 && large) {
            for (; m - i >= row_tile; i += row_tile)
                cob_sme_dot_rows(16, count, a + (size_t)i * lda + p, lda, vector, c + i, p == 0, 1,
                                 128, 4);
        } else if (ldc == 1 && (lda & 127) && !conflict) {
            for (; m - i >= row_tile; i += row_tile)
                cob_sme_dot_rows(16, count, a + (size_t)i * lda + p, lda, vector, c + i, p == 0, 1,
                                 0, 4);
        } else if (ldc == 1) {
            for (; m - i >= row_tile; i += row_tile)
                cob_sme_dot_rows(16, count, a + (size_t)i * lda + p, lda, vector, c + i, p == 0, 4,
                                 0, 4);
        } else {
            for (; m - i >= row_tile; i += row_tile) {
                cob_sme_dot_tile(row_tile, count, a + (size_t)i * lda + p, lda, vector,
                                 c + (size_t)i * ldc, ldc, p == 0);
            }
        }
        if (i < m) {
            cob_sme_dot_tile(m - i, count, a + (size_t)i * lda + p, lda, vector,
                             c + (size_t)i * ldc, ldc, p == 0);
        }
        p += count;
    }
    return 1;
}

/* Up to sixteen dot products share ZA. Each row of A is read once
   for all columns. The width is constant at each streaming call site. */
COB_SME_INLINE void cob_sme_dot_step(int rows, int cols, const float *a, int lda, const float *b,
                                     int kc, svcount_t live) __arm_streaming __arm_inout("za")
{
    const svfloat32x4_t b0 = svld1_f32_x4(live, b);
    const svfloat32x4_t b1 = svld1_f32_x4(live, b + kc);
    const svfloat32x4_t b2 = cols > 2 ? svld1_f32_x4(live, b + 2 * kc) : b0;
    const svfloat32x4_t b3 = cols > 3 ? svld1_f32_x4(live, b + 3 * kc) : b1;
    for (int i = 0; i < rows; ++i) {
        const float *row = a + (size_t)i * lda;
        const svfloat32x4_t x = svld1_f32_x4(live, row);
        svmla_za32_f32_vg1x4(i * cols, x, b0);
        svmla_za32_f32_vg1x4(i * cols + 1, x, b1);
        if (cols > 2) svmla_za32_f32_vg1x4(i * cols + 2, x, b2);
        if (cols > 3) svmla_za32_f32_vg1x4(i * cols + 3, x, b3);
    }
}

COB_SME_INLINE void cob_sme_dots(int rows, int cols, int depth, const float *a, int lda,
                                 const float *b, int kc, float *c,
                                 int first) __arm_streaming __arm_inout("za")
{
    svzero_za();
    int p = 0;
    for (; depth - p >= 64; p += 64)
        cob_sme_dot_step(rows, cols, a + p, lda, b + p, kc, svptrue_c32());
    if (p < depth)
        cob_sme_dot_step(rows, cols, a + p, lda, b + p, kc, svwhilelt_c32_u64(p, depth, 4));
    cob_sme_finish_dots(rows * cols, c, 1, first);
}

/* The tile overwrites C with its current slab. Carry the running
   total in pairs of FP64 vectors. Only scratch contains padding.
   Up to 16 rows of 4 columns fit, including the final masked group. */
COB_SME_INLINE void cob_sme_collect_dots(float *c, double *sum, int count, int first,
                                         int last) __arm_streaming
{
    const svbool_t all = svptrue_b64();
    for (int r = 0; r < count; r += 16) {
        const svbool_t live = svwhilelt_b32_s32(r, count);
        const svfloat32_t x = svld1_f32(live, c + r);
        svfloat64_t even = cob_sme_widen(x, 0), odd = cob_sme_widen(x, 1);
        if (!first) {
            even = svadd_f64_x(all, even, svld1_f64(all, sum + r));
            odd = svadd_f64_x(all, odd, svld1_f64(all, sum + r + 8));
        }
        if (last) {
            svst1_f32(live, c + r, svtrn1_f32(svcvt_f32_f64_x(all, even),
                                               svcvt_f32_f64_x(all, odd)));
        } else {
            svst1_f64(all, sum + r, even);
            svst1_f64(all, sum + r + 8, odd);
        }
    }
}

COB_SME_INLINE void cob_sme_multi_columns(int m, int cols, int k, const float *a, int lda,
                                          const float *b, float *c, int kc,
                                          float *pack) __arm_streaming __arm_inout("za")
{
    _Alignas(64) double sum[16 * 4];
    /* The compact dispatch budgets up to seven slabs in FP32.
       It only requests more for products with at most 16 rows. */
    const int widen = m <= 16 && k > 7 * kc;
    const int tile = cols == 2 ? 8 : 4;
    for (int t = 0; t < k;) {
        const int depth = k - t < kc ? k - t : kc;
        /* Deinterleave each depth slab once. All subsequent tiles read
           from the same two, three or four contiguous vectors. */
        for (int p = 0; p < depth; p += 16) {
            const svbool_t live = svwhilelt_b32_s32(p, depth);
            const float *src = b + (size_t)(p + t) * cols;
            float *out = pack + p;
            if (cols == 2) {
                svfloat32x2_t v = svld2_f32(live, src);
                svst1_f32(live, out, svget2_f32(v, 0));
                svst1_f32(live, out + kc, svget2_f32(v, 1));
            } else if (cols == 3) {
                svfloat32x3_t v = svld3_f32(live, src);
                svst1_f32(live, out, svget3_f32(v, 0));
                svst1_f32(live, out + kc, svget3_f32(v, 1));
                svst1_f32(live, out + 2 * kc, svget3_f32(v, 2));
            } else {
                svfloat32x4_t v = svld4_f32(live, src);
                svst1_f32(live, out, svget4_f32(v, 0));
                svst1_f32(live, out + kc, svget4_f32(v, 1));
                svst1_f32(live, out + 2 * kc, svget4_f32(v, 2));
                svst1_f32(live, out + 3 * kc, svget4_f32(v, 3));
            }
        }
        /* For short sums a single group of sixteen lanes is enough.
           Use the original four-group kernel on a large stream of A. */
        if (k == depth && k <= 1088 && (k < 512 || (size_t)m * k < 3 * 1024 * 1024)) {
            const size_t height = cols == 2 ? 32 : 16;
            size_t i = 0;
            for (; i + height <= (size_t)m; i += height)
                cob_sme_strip_dots(height, cols, k, a + i * lda, lda, pack, kc, c + i * cols);
            if (i < (size_t)m)
                cob_sme_strip_dots(m - i, cols, k, a + i * lda, lda, pack, kc, c + i * cols);
            return;
        }
        int i = 0;
        for (; m - i >= tile; i += tile)
            cob_sme_few_tile(cols, depth, a + (size_t)i * lda + t, lda, pack, kc,
                             c + (size_t)i * cols, !t || widen);
        if (i < m)
            cob_sme_dots(m - i, cols, depth, a + (size_t)i * lda + t, lda, pack, kc,
                         c + (size_t)i * cols, !t || widen);
        if (widen) cob_sme_collect_dots(c, sum, m * cols, !t, t + depth == k);
        t += depth;
    }
}

__arm_new("za") __arm_locally_streaming static int cob_sme_dot_panel(int m, int n, int k,
                                                                     const float *a, int lda,
                                                                     const float *b, float *c,
                                                                     int kc, float *pack)
{
    if (svcntsw() != 16) return 0;
    if (n == 2)
        cob_sme_multi_columns(m, 2, k, a, lda, b, c, kc, pack);
    else if (n == 3)
        cob_sme_multi_columns(m, 3, k, a, lda, b, c, kc, pack);
    else
        cob_sme_multi_columns(m, 4, k, a, lda, b, c, kc, pack);
    return 1;
}

__attribute__((visibility("hidden"))) int cob_sme_few_columns(int m, int n, int k, const float *a,
                                                              int lda, const float *b, float *c,
                                                              int max_depth)
{
    const int kc = k < max_depth ? k : max_depth;
    const size_t count = (size_t)((kc + 15) & ~15) * n;
    _Alignas(64) float local[2048];
    float *pack = count <= 2048 ? local : aligned_alloc(64, count * sizeof(float));
    if (!pack) return 0;
    const int done = cob_sme_dot_panel(m, n, k, a, lda, b, c, kc, pack);
    if (pack != local) free(pack);
    return done;
}
