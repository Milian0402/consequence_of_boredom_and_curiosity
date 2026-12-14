/* Internal path for A times its exact transpose. The caller either
   writes the diagonal from sums or passes NULL to compute in FP64.
   A rejection after the input check requires a full overwrite. */

/* Pack sixteen rows at a time into the two halves of a 32-wide
   panel. Before using symmetry compare every value with B. */
COB_SME_INLINE int cob_sme_gram_pack(size_t m, size_t k, const float *a, size_t lda, const float *b,
                                     size_t ldb, float *packed, size_t kp,
                                     double *sums) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svbool_t dm = svptrue_b64();
    const size_t padded = (m + 31) / 32 * 32;
    for (size_t ib = 0; ib < m; ib += 64) {
        size_t end = min_size(padded, ib + 64);
        for (size_t jb = 0; jb < k; jb += 512) {
            const size_t stop = min_size(k, jb + 512);
            svuint32_t diff = svdup_u32(0);
            for (size_t i = ib; i < end; i += 16) {
                const svbool_t live = svwhilelt_b32_u64(i, m);
                float *out = packed ? packed + i / 32 * 32 * kp + (i % 32) : NULL;
                if (i >= m) {
                    if (!packed) continue;
                    for (size_t j = jb; j < stop; j += 16)
                        for (int r = 0; r < 16; r++)
                            svst1_f32(pg, out + (j + r) * 32, svdup_f32(0.f));
                    continue;
                }
                /* FP32 to FP64 conversions read even lanes. Interleave
                   the odd lanes into a separate accumulator. */
                svfloat64_t x0 = sums && jb ? svld1_f64(dm, sums + i) : svdup_f64(0.);
                svfloat64_t x1 = sums && jb ? svld1_f64(dm, sums + i + 8) : svdup_f64(0.);
                for (size_t j = jb; j < stop; j += 16) {
                    const float *from = a + i * lda + j;
                    const size_t dst = j * ldb + i;
                    if (m - i < 16 || k - j < 16) {
                        svbool_t good = svwhilelt_b32_u64(j, k);
                        for (size_t r = 0; r < 16; r++) {
                            svfloat32_t x =
                                r < m - i ? svld1_f32(good, from + r * lda) : svdup_f32(0.f);
                            svwrite_hor_za32_f32_m(0, r, pg, x);
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (int q = 0; q < 16; q += 4) {
                            const float *src = from + q * lda;
                            svfloat32x4_t group = svcreate4_f32(
                                svld1_f32(pg, src), svld1_f32(pg, src + lda),
                                svld1_f32(pg, src + 2 * lda), svld1_f32(pg, src + 3 * lda));
                            svwrite_hor_za32_f32_vg4(0, q, group);
                        }
                    }
#pragma clang loop unroll(full)
                    for (int t = 0; t < 16; t += 4) {
                        svfloat32x4_t x = svread_ver_za32_f32_vg4(0, t);
#define PAIR(lane)                                                                                 \
    do {                                                                                           \
        svfloat32_t z = svget4_f32(x, lane);                                                       \
        if (packed) {                                                                              \
            svfloat64_t v0 = svcvt_f64_f32_x(dm, z);                                               \
            svfloat64_t v1 = svcvt_f64_f32_x(dm, svtrn2_f32(z, z));                                \
            x0 = svmla_f64_x(dm, x0, v0, v0);                                                      \
            x1 = svmla_f64_x(dm, x1, v1, v1);                                                      \
            svst1_f32(pg, out + (j + t + lane) * 32, z);                                           \
        }                                                                                          \
        if (j + t + lane < k) {                                                                    \
            const svfloat32_t other = svld1_f32(live, b + dst + (t + lane) * ldb);                 \
            diff = svorr_u32_x(                                                                    \
                pg, diff,                                                                          \
                sveor_u32_x(pg, svreinterpret_u32_f32(z), svreinterpret_u32_f32(other)));          \
        }                                                                                          \
    } while (0)
                        PAIR(0);
                        PAIR(1);
                        PAIR(2);
                        PAIR(3);
#undef PAIR
                    }
                }
                if (sums) {
                    svst1_f64(dm, sums + i, x0);
                    svst1_f64(dm, sums + i + 8, x1);
                }
            }
            if (svmaxv_u32(pg, diff)) return 0;
        }
    }
    return 1;
}

/* The Gram and packed interfaces share a 32-by-32 tile. The
   caller supplies the initial ZA contents and an even depth.
   Consume two depth positions with each four-vector load. */
COB_SME_INLINE void cob_sme_accum32_even(size_t depth, const float *a,
                                      const float *b) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t all = svptrue_c32();
#pragma clang loop unroll_count(2)
    for (size_t t = 0; t < depth; t += 2) {
        const svfloat32x4_t x = svld1_f32_x4(all, a + 32 * t), y = svld1_f32_x4(all, b + 32 * t);
#define T(q)                                                                                       \
    do {                                                                                           \
        svmopa_za32_f32_m(0, pg, pg, svget4_f32(x, q), svget4_f32(y, q));                          \
        svmopa_za32_f32_m(1, pg, pg, svget4_f32(x, q), svget4_f32(y, q + 1));                      \
        svmopa_za32_f32_m(2, pg, pg, svget4_f32(x, q + 1), svget4_f32(y, q));                      \
        svmopa_za32_f32_m(3, pg, pg, svget4_f32(x, q + 1), svget4_f32(y, q + 1));                  \
    } while (0)
        T(0);
        T(2);
#undef T
    }
}

/* Read the lower tile horizontally. On the final pass write the
   combined result back to ZA so a vertical read produces the other
   triangle without fetching or adding another partial sum. */
COB_SME_INLINE void cob_sme_drain32(size_t rows, size_t cols, float *out, size_t ldc, bool copy,
                                       bool add, bool reuse) __arm_streaming __arm_inout("za")
{
    const svbool_t pg = svptrue_b32();
    const svcount_t active = svwhilelt_c32_u64(0, cols, 2);
    for (uint32_t r = 0; r < 16; r++) {
#define SAVE(read, q, s, delta)                                                                    \
    do {                                                                                           \
        if (r + delta < rows) {                                                                    \
            float *target = out + (r + delta) * ldc;                                               \
            svfloat32_t x = read(svdup_f32(0.f), pg, q, r);                                        \
            svfloat32_t y = read(svdup_f32(0.f), pg, s, r);                                        \
            if (add) {                                                                             \
                svfloat32x2_t prev = svld1_f32_x2(active, target);                                 \
                x = svadd_f32_x(pg, x, svget2_f32(prev, 0));                                       \
                y = svadd_f32_x(pg, y, svget2_f32(prev, 1));                                       \
            }                                                                                      \
            if (reuse) {                                                                           \
                svwrite_hor_za32_f32_m(q, r, pg, x);                                               \
                svwrite_hor_za32_f32_m(s, r, pg, y);                                               \
            }                                                                                      \
            svst1_f32_x2(active, target, svcreate2_f32(x, y));                                     \
        }                                                                                          \
    } while (0)
        if (copy) {
            SAVE(svread_ver_za32_f32_m, 0, 2, 0);
            SAVE(svread_ver_za32_f32_m, 1, 3, 16);
        } else {
            SAVE(svread_hor_za32_f32_m, 0, 1, 0);
            SAVE(svread_hor_za32_f32_m, 2, 3, 16);
        }
#undef SAVE
    }
}

/* A high intermediate dot can cancel by the end of K. Check after
   every slab, including the last. The growing thresholds allow for
   typical mixed-sign variation and are empirical. */
COB_SME_INLINE float cob_sme_gram_limit(size_t depth) __arm_streaming
{
    if (depth <= 512) return 64.f;
    if (depth <= 1024) return 88.f;
    if (depth <= 2048) return 112.f;
    if (depth <= 4096) return 160.f;
    if (depth <= 8192) return 200.f;
    if (depth <= 16384) return 256.f;
    return depth <= 32768 ? 384.f : 512.f;
}

__arm_locally_streaming __arm_new("za") static int cob_sme_gram_compute(
    size_t m, size_t k, const float *a, size_t lda, const float *b, size_t ldb, float *c,
    size_t ldc, float *packed, size_t kp, double *sums)
{
    if (svcntsw() != 16 || !cob_sme_gram_pack(m, k, a, lda, b, ldb, packed, kp, sums)) return 0;
    for (size_t ib = 0; ib < m; ib += 512) {
        size_t limit = min_size(ib + 512, m);
        for (size_t p = 0; p < kp;) {
            const size_t span = min_size(kp - p, 512);
            for (size_t j = 0; j < limit; j += 32)
                for (size_t i = j > ib ? j : ib; i < limit; i += 32) {
                    const size_t rows = min_size(m - i, 32), cols = min_size(m - j, 32);
                    svzero_za();
                    cob_sme_accum32_even(span, packed + i * kp + p * 32, packed + j * kp + p * 32);
                    const bool upper = i != j && p + span == kp;
                    cob_sme_drain32(rows, cols, c + i * ldc + j, ldc, false, p != 0, p && upper);
                    if (upper)
                        cob_sme_drain32(cols, rows, c + j * ldc + i, ldc, true, false, false);
                }
            /* The diagonal is restored from FP64 norms by the caller.
               Inspect only initialized tiles in the lower triangle. */
            for (size_t i = ib; i < limit; ++i) c[i * ldc + i] = 0;
            if (!cob_sme_below(c + ib * ldc, limit - ib, limit, ldc, cob_sme_gram_limit(p + span),
                               ib, true))
                return 0;
            p += span;
        }
    }
    return 1;
}

__arm_locally_streaming __arm_new("za") static int cob_sme_gram_verify(size_t m, size_t k,
                                                                       const float *a, size_t lda,
                                                                       const float *b, size_t ldb)
{
    return svcntsw() == 16 && cob_sme_gram_pack(m, k, a, lda, b, ldb, NULL, 0, NULL);
}

/* Compute the lower block triangle in FP64. For regular mixed-sign
   products only the diagonal norms need double precision. */
__attribute__((visibility("hidden"))) int cob_sme_gram(size_t m, size_t k, const float *a,
                                                       size_t lda, const float *b, size_t ldb,
                                                       float *c, size_t ldc, double *sums)
{
    if (!m || !k || m > INT32_MAX || k > 65536 || lda < k || ldb < m || ldc < m) return 0;
    if (!sums) {
        if (!cob_sme_gram_verify(m, k, a, lda, b, ldb)) return 0;
        for (size_t i = 0; i < m; i += 192) {
            const size_t rows = min_size(192, m - i);
            if (!cob_sgemm_sme_wide(rows, i + rows, k, a + i * lda, lda, b, ldb, c + i * ldc, ldc,
                                    0))
                return 0;
            for (size_t j = 0; j < i; j += 8) {
                size_t limit = min_size(i, j + 8);
                for (size_t row = i; row < i + rows; ++row)
                    for (size_t col = j; col < limit; ++col)
                        c[col * ldc + row] = c[row * ldc + col];
            }
        }
        return 1;
    }
    const size_t kp = (k + 15) / 16 * 16, mp = (m + 31) / 32 * 32;
    const size_t bytes = kp * mp * sizeof(float);
    if (bytes > 128u * 1024 * 1024) return 0;
    float *packed = aligned_alloc(128, bytes);
    if (!packed) return 0;
    int ok = cob_sme_gram_compute(m, k, a, lda, b, ldb, c, ldc, packed, kp, sums);
    free(packed);
    return ok;
}
