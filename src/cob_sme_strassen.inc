// SPDX-License-Identifier: Apache-2.0
// Uses the MaxMulSK-derived packing and tile routines in
// third_party/maxmulsk/strassen_leaf.c. See that directory for attribution.

/* One or two levels of seven products per level, in a single streaming
   region. m, n and k are the dimensions of each innermost product.
   The workspace is private to the call and reused by every product. */
typedef struct {
    size_t m, n, k, kc, nc, lda, ldb, ldc;
    float *packed_a;
    float *packed_b;
    float *product;
} FusedWorkspace;

#ifndef COB_FUSED_MC
#define COB_FUSED_MC 128
#endif

/* Four 64-column tiles times eight 16-row tiles divide up the
   reduction. Each of the 32 tiles copies a disjoint span of the next
   B group, optionally adding or subtracting another quadrant. */
__attribute__((noinline)) static void
cob_fused_first_rows(float *c, size_t ldc, const float *ap, float *bp, size_t kc, size_t depth,
                     size_t width, bool first, const float *b, ptrdiff_t delta, int sign,
                     size_t ldb) __arm_streaming __arm_inout("za")
{
    const size_t span = depth / 32, copied = span * 32;
    for (size_t j = 0; j < width; j += 64) {
        const size_t next = (j / 256 + 1) * 256;
        const float *right = bp + j * kc;
        if (next < width && j % 256 == 0 && copied < depth)
            fused_pack_b(b, delta, sign, ldb, next, 256, copied, depth - copied, kc,
                         bp + next * kc + copied * 64);
        for (size_t i = 0; i < 128; i += 16) {
            const float *left = ap + i * kc;
            float *out = c + i * ldc + j;
            if (!first && i + 32 <= 128) prefetch_c_tile(out + 16 * ldc, ldc);
            svzero_za();
            if (next < width) {
                const size_t offset = (j % 256 / 64 * 8 + i / 16) * span;
                const float *in = b + next + offset * ldb;
                float *dest = bp + next * kc + offset * 64;
                if (!sign)
                    cob_sme_advance(left, right, depth, in, ldb, dest, kc * 64, 8);
                else if (sign > 0)
                    cob_sme_advance_sum(left, right, depth, in, ldb, dest, kc * 64, 8, delta, 1);
                else
                    cob_sme_advance_sum(left, right, depth, in, ldb, dest, kc * 64, 8, delta, -1);
                if (copied < depth)
                    micro_kernel_1x4(left + copied * 16, right + copied * 64, depth - copied);
            } else
                micro_kernel_1x4(left, right, depth);
            if (!first) add_c_into_za(out, ldc);
            store_za(out, ldc);
        }
    }
}

/* The first two full tiles of each row panel each prepare half of
   the next panel of A. Already packed panels are reused on later
   column blocks. The last incomplete row tile is handled separately. */
__attribute__((noinline)) static void
cob_fused_first_cols(FusedWorkspace *w, float *c, size_t ldc, size_t i, const float *a,
                     ptrdiff_t delta, int sign, size_t depth,
                     bool first) __arm_streaming __arm_inout("za")
{
    const size_t kc = w->kc;
    for (size_t j = 0; j < 128; j += 64) {
        const float *right = w->packed_b + j * kc;
        for (size_t row = i; row < i + COB_FUSED_MC; row += 16) {
            const size_t off = row + COB_FUSED_MC;
            const float *left = w->packed_a + row * kc;
            float *out = c + row * ldc + j;
            if (!first && row + 32 <= w->m) prefetch_c_tile(out + 16 * ldc, ldc);
            svzero_za();
            if (off + 16 <= w->m) {
                const float *in = a + off * w->lda;
                float *next = w->packed_a + off * kc;
                if (!sign)
                    cob_sme_advance_a(left, right, depth, in, w->lda, next, j != 0);
                else if (sign > 0)
                    cob_sme_advance_a_sum(left, right, depth, in, w->lda, next, j != 0, delta, 1);
                else
                    cob_sme_advance_a_sum(left, right, depth, in, w->lda, next, j != 0, delta, -1);
            } else
                micro_kernel_1x4(left, right, depth);
            if (!first) add_c_into_za(out, ldc);
            store_za(out, ldc);
        }
    }
}

/* Reuse the packed sum of A across all column blocks. The last two
   products add directly to the accumulated output quadrants. */
__attribute__((noinline)) static void
fused_product(FusedWorkspace *w, const float *a, const float *a2, int add_a, const float *b,
              const float *b2, int add_b, float *c, size_t ldc,
              bool accumulate) __arm_streaming __arm_inout("za")
{
    const size_t m = w->m, n = w->n, k = w->k, kc = w->kc, nc = w->nc;
    const ptrdiff_t da = a2 ? a2 - a : 0, db = b2 ? b2 - b : 0;
    PfCursor cursor = {0};
    _Alignas(64) float scratch[16 * 64];
    for (size_t kk = 0; kk < k; kk += kc) {
        size_t klen = min_size(kc, k - kk);
        /* Rows that pack B need their own A, as does the first
           group that will start packing A for subsequent rows. */
        const size_t lead = nc >= 512 && n >= 512 && m >= 128 && klen >= 32 ? 128 : 0;
        const size_t first_a = nc >= 128 && n >= 128 ? min_size(m, lead + COB_FUSED_MC) : m;
        if (add_a == 0)
            fused_pack_a(a, 0, 0, w->lda, first_a, kk, klen, kc, w->packed_a);
        else if (add_a > 0)
            fused_pack_a(a, da, 1, w->lda, first_a, kk, klen, kc, w->packed_a);
        else
            fused_pack_a(a, da, -1, w->lda, first_a, kk, klen, kc, w->packed_a);
        if (first_a < m && m % 16) {
            const size_t last = m / 16 * 16;
            fused_pack_a(a + last * w->lda, da, add_a, w->lda, m % 16, kk, klen, kc,
                         w->packed_a + last * kc);
        }
        for (size_t jj = 0; jj < n; jj += nc) {
            size_t nn = min_size(nc, n - jj);
            /* One group of four packed panels starts the stream. Each
               group fills its successor while computing the first rows.
               A partial group still uses the predicated pack. */
            const size_t full = nn / 256 * 256;
            const size_t rows = full >= 512 && m >= 128 && klen >= 32 ? 128 : 0;
            const size_t prefix = rows ? 256 : nn;
            float *bp = w->packed_b;
            const bool first = kk == 0 && !accumulate;
            if (add_b == 0)
                fused_pack_b(b, 0, 0, w->ldb, jj, prefix, kk, klen, kc, bp);
            else if (add_b > 0)
                fused_pack_b(b, db, 1, w->ldb, jj, prefix, kk, klen, kc, bp);
            else
                fused_pack_b(b, db, -1, w->ldb, jj, prefix, kk, klen, kc, bp);
            if (rows) {
                cob_fused_first_rows(c + jj, ldc, w->packed_a, bp, kc, klen, full, first,
                                     b + kk * w->ldb + jj, db, add_b, w->ldb);
                if (full < nn) {
                    fused_pack_b(b, db, add_b, w->ldb, jj + full, nn - full, kk, klen, kc,
                                 bp + full * kc);
                    compute_block(c, ldc, 0, rows, jj + full, nn - full, klen, first, kc, kc,
                                  w->packed_a, bp + full * kc, scratch, &cursor);
                }
            }
            for (size_t i = rows; i < m; i += COB_FUSED_MC) {
                const size_t mm = min_size(COB_FUSED_MC, m - i);
                size_t skip = 0;
                if (jj == 0 && first_a < m && i + COB_FUSED_MC + 16 <= m) {
                    cob_fused_first_cols(w, c, ldc, i, a + kk, da, add_a, klen, first);
                    skip = 128;
                }
                if (skip < nn)
                    compute_block(c, ldc, i, mm, jj + skip, nn - skip, klen, first, kc, kc,
                                  w->packed_a + i * kc, bp + skip * kc, scratch, &cursor);
            }
        }
    }
}

COB_SME_INLINE void fused_merge_first(size_t m, size_t n, size_t ldc, float *c11, const float *c12,
                                      float *c21, float *c22) __arm_streaming
{
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; j += 16) {
            const svbool_t pg = svwhilelt_b32_u64(j, n);
            size_t pos = i * ldc + j;
            svfloat32_t m1 = svld1_f32(pg, c22 + pos), m2 = svld1_f32(pg, c21 + pos);
            svfloat32_t m4 = svld1_f32(pg, c11 + pos), m3 = svld1_f32(pg, c12 + pos);
            svst1_f32(pg, c11 + pos, svadd_f32_x(pg, m1, m4));
            svst1_f32(pg, c21 + pos, svadd_f32_x(pg, m2, m4));
            svst1_f32(pg, c22 + pos, svadd_f32_x(pg, svsub_f32_x(pg, m1, m2), m3));
        }
    }
}

COB_SME_INLINE void fused_merge_fifth(size_t m, size_t n, size_t ldc, float *c11, float *c12,
                                      const float *tmp, size_t stride) __arm_streaming
{
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; j += 16) {
            const svbool_t pg = svwhilelt_b32_u64(j, n);
            size_t pos = i * ldc + j;
            svfloat32_t p = svld1_f32(pg, tmp + i * stride + j);
            svst1_f32(pg, c11 + pos, svsub_f32_x(pg, svld1_f32(pg, c11 + pos), p));
            svst1_f32(pg, c12 + pos, svadd_f32_x(pg, svld1_f32(pg, c12 + pos), p));
        }
    }
}

__attribute__((noinline)) static void fused_level(FusedWorkspace *w, const float *a, const float *b,
                                                  float *c) __arm_streaming __arm_inout("za")
{
    const size_t m = w->m, n = w->n, k = w->k, ldc = w->ldc;
    const float *a11 = a, *a12 = a + k, *a21 = a + m * w->lda, *a22 = a21 + k;
    const float *b11 = b, *b12 = b + n, *b21 = b + k * w->ldb, *b22 = b21 + n;
    float *c11 = c, *c12 = c + n, *c21 = c + m * ldc, *c22 = c21 + n;
    /* Form M1 - M2 directly. A large M4 can destroy this difference
       if it is added to both terms before the subtraction. */
    fused_product(w, a21, a22, 1, b11, NULL, 0, c21, ldc, false);
    fused_product(w, a11, NULL, 0, b12, b22, -1, c12, ldc, false);
    fused_product(w, a22, NULL, 0, b21, b11, -1, c11, ldc, false);
    fused_product(w, a11, a22, 1, b11, b22, 1, c22, ldc, false);
    fused_merge_first(m, n, ldc, c11, c12, c21, c22);
    /* Complete M5 before adding it to C12 and subtracting it from C11.
       A single column block of temporary output is enough, independent
       of the number of depth panels. */
    FusedWorkspace slab = *w;
    for (size_t col = 0; col < n; col += w->nc) {
        slab.n = min_size(w->nc, n - col);
        float *tmp = w->product;
        fused_product(&slab, a11, a12, 1, b22 + col, NULL, 0, tmp, w->nc, false);
        fused_merge_fifth(m, slab.n, ldc, c11 + col, c12 + col, tmp, w->nc);
    }
    fused_product(w, a21, a11, -1, b11, b12, 1, c22, ldc, true);
    fused_product(w, a12, a22, -1, b21, b22, 1, c11, ldc, true);
}

__attribute__((noinline)) static void fused_outer_input(float *out, size_t m, size_t n,
                                                        const float *x, const float *y, size_t ld,
                                                        int sign) __arm_streaming
{
    const svcount_t all = svptrue_c32();
    /* Both operands are quadrants of the same matrix. */
    const ptrdiff_t dif = y - x;
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j += 64) {
            const float *src = x + i * ld + j;
            svfloat32x4_t z = sign > 0 ? load_four(src, dif, 1, all) : load_four(src, dif, -1, all);
            svstnt1_f32_x4(all, out + i * n + j, z);
        }
}

__attribute__((noinline)) static void fused_outer_add(float *out, size_t m, size_t n, size_t ld,
                                                      const float *tmp) __arm_streaming
{
    const svcount_t all = svptrue_c32();
    const svbool_t pg = svptrue_b32();
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j += 64) {
            svfloat32x4_t x = svld1_f32_x4(all, out + i * ld + j),
                          y = svld1_f32_x4(all, tmp + i * n + j);
#define COB_OUTER_SUM(b) svadd_f32_x(pg, svget4_f32(x, b), svget4_f32(y, b))
            svstnt1_f32_x4(all, out + i * ld + j,
                           svcreate4_f32(COB_OUTER_SUM(0), COB_OUTER_SUM(1), COB_OUTER_SUM(2),
                                         COB_OUTER_SUM(3)));
#undef COB_OUTER_SUM
        }
}

__arm_locally_streaming __arm_new("za") static int fused_tiles(FusedWorkspace *w, const float *a,
                                                               const float *b, float *c,
                                                               float *work)
{
    if (svcntsw() != 16) return 0;
    if (!work) {
        fused_level(w, a, b, c);
        return 1;
    }
    /* The outer products share a single inner workspace and one
       streaming region. Only the leading dimensions change between
       quadrant views and compact sums. The half-widths are all
       multiples of 64, so the outer passes need no partial vectors. */
    const size_t m = w->m * 2, n = w->n * 2, k = w->k * 2, lda = w->lda, ldb = w->ldb, ldc = w->ldc;
    float *x = work, *y = work + m * k, *tmp = work + m * k + k * n;
    const float *a11 = a, *a12 = a + k, *a21 = a + m * lda, *a22 = a21 + k;
    const float *b11 = b, *b12 = b + n, *b21 = b + k * ldb, *b22 = b21 + n;
    float *c11 = c, *c12 = c + n, *c21 = c + m * ldc, *c22 = c21 + n;
    fused_outer_input(x, m, k, a21, a22, lda, 1);
    w->lda = k;
    fused_level(w, x, b11, c21);

    w->lda = lda;
    w->ldb = n;
    fused_outer_input(y, k, n, b12, b22, ldb, -1);
    fused_level(w, a11, y, c12);
    fused_outer_input(y, k, n, b21, b11, ldb, -1);
    fused_level(w, a22, y, c11);

    w->lda = k;
    fused_outer_input(x, m, k, a11, a22, lda, 1);
    fused_outer_input(y, k, n, b11, b22, ldb, 1);
    fused_level(w, x, y, c22);
    fused_merge_first(m, n, ldc, c11, c12, c21, c22);
    w->ldb = ldb;
    w->ldc = n;
    fused_outer_input(x, m, k, a11, a12, lda, 1);
    fused_level(w, x, b22, tmp);
    fused_merge_fifth(m, n, ldc, c11, c12, tmp, n);
    w->ldb = n;
    fused_outer_input(x, m, k, a21, a11, lda, -1);
    fused_outer_input(y, k, n, b11, b12, ldb, 1);
    fused_level(w, x, y, tmp);
    fused_outer_add(c22, m, n, ldc, tmp);
    fused_outer_input(x, m, k, a12, a22, lda, -1);
    fused_outer_input(y, k, n, b21, b22, ldb, 1);
    fused_level(w, x, y, tmp);
    fused_outer_add(c11, m, n, ldc, tmp);
    return 1;
}

#ifndef COB_FUSED_KC
#define COB_FUSED_KC 1536
#endif
#ifndef COB_FUSED_NC
#define COB_FUSED_NC 1536
#endif
#if COB_FUSED_MC < 16 || COB_FUSED_MC % 16 || COB_FUSED_NC < 64 || COB_FUSED_NC % 64 ||            \
    COB_FUSED_KC < 64 || COB_FUSED_KC % 64
#error "Fused blocks require 16-row, 64-column and 64-depth alignment"
#endif

/* A second Strassen level can add several rounded products to the
   same output. With larger input magnitudes, shorten the innermost
   chains. This is a risk estimate based on dispersed samples. */
static float cob_fused_peak(const float *src, size_t stride, size_t count)
{
    float peak = 0.f;
    for (size_t t = 0; t < 8; ++t) {
        const float *row = src + ((count - 1) * t / 7) * stride;
        for (int j = 0; j < 32; ++j) {
            float v = __builtin_fabsf(row[j]);
            if (v > peak) peak = v;
        }
    }
    return peak;
}

int cob_sgemm_sme_fused_tiles(int rows, int cols, int depth, const float *a, int lda,
                              const float *b, int ldb, float *c, int ldc)
{
    if (rows < 32 || cols < 32 || depth < 128 || rows > 16384 || cols > 16384 || depth > 32768 ||
        rows % 2 || cols % 2 || depth % 2)
        return 0;
    const size_t r = rows, width = cols, d = depth;
    bool two = cob_sme_two_levels(rows, cols, depth);
    for (;;) {
        const size_t div = two ? 4 : 2;
        const size_t m = r / div, n = width / div, k = d / div;
        /* Balance the last two blocks instead of ending on a narrow panel. */
        size_t k_limit = COB_FUSED_KC;
        if (two && k_limit > 640 && cob_fused_peak(a, lda, r) * cob_fused_peak(b, ldb, d) > .5f)
            k_limit = 640;
        const size_t n_limit = COB_FUSED_NC;
        const size_t kparts = (k + k_limit - 1) / k_limit;
        const size_t kc = (k + 64 * kparts - 1) / (64 * kparts) * 64;
        const size_t nparts = (n + n_limit - 1) / n_limit;
        const size_t nc = (n + 64 * nparts - 1) / (64 * nparts) * 64;
        const size_t packed_a = (m + 15) / 16 * 16 * kc, packed_b = nc * kc;
        const size_t outer = two ? 4 * (m * k + k * n + m * n) : 0;
        float *workspace =
            aligned_alloc(64, (packed_a + packed_b + m * nc + outer) * sizeof(float));
        /* Under memory pressure retry with just the inner panels. */
        if (!workspace) {
            if (!two) return 0;
            two = false;
            continue;
        }
        FusedWorkspace w = {
            .m = m,
            .n = n,
            .k = k,
            .kc = kc,
            .nc = nc,
            .lda = (size_t)lda,
            .ldb = (size_t)ldb,
            .ldc = (size_t)ldc,
            .packed_a = workspace,
            .packed_b = workspace + packed_a,
            .product = workspace + packed_a + packed_b,
        };
        int ok = fused_tiles(&w, a, b, c, two ? w.product + m * nc : NULL);
        free(workspace);
        return ok;
    }
}

int cob_sgemm_strassen_fused_square(int n, const float *a, int lda, const float *b, int ldb,
                                    float *c, int ldc)
{
    if (n < 128 || n % 128 != 0) return 0;
    return cob_sgemm_sme_fused_tiles(n, n, n, a, lda, b, ldb, c, ldc);
}
