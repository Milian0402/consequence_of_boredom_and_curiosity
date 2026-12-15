/* x86 one-shot packing, AVX2 and AVX-512 tiles and edge handling. */

/* 6 independent rows, each holding two 8-float accumulation vectors. */
__attribute__((target("avx2,fma")))
static void cob_sgemm_tile_avx2(int k, const float* a, const float* b,
    float* c, int ldc, int resume)
{
    __m256 left[6], right[6];
    for (int i = 0; i < 6; ++i) {
        const float* row = c + (size_t)i * ldc;
        left[i] = resume ? _mm256_loadu_ps(row) : _mm256_setzero_ps();
        right[i] = resume ? _mm256_loadu_ps(row + 8) : _mm256_setzero_ps();
    }
    for (int p = 0; p < k; ++p) {
        const __m256 b0 = _mm256_load_ps(b);
        const __m256 b1 = _mm256_load_ps(b + 8);
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            const __m256 av = _mm256_set1_ps(a[i]);
            left[i] = _mm256_fmadd_ps(av, b0, left[i]);
            right[i] = _mm256_fmadd_ps(av, b1, right[i]);
        }
        a += 6;
        b += 16;
    }
    for (int i = 0; i < 6; ++i) {
        float* row = c + (size_t)i * ldc;
        _mm256_storeu_ps(row, left[i]);
        _mm256_storeu_ps(row + 8, right[i]);
    }
}

/* 8 independent rows, each holding two 16-float accumulation vectors. */
__attribute__((target("avx512f,fma")))
static void cob_sgemm_tile_avx512(int k, const float* a, const float* b,
    float* c, int ldc, int resume)
{
    __m512 left[8], right[8];
    for (int i = 0; i < 8; ++i) {
        const float* row = c + (size_t)i * ldc;
        left[i] = resume ? _mm512_loadu_ps(row) : _mm512_setzero_ps();
        right[i] = resume ? _mm512_loadu_ps(row + 16) : _mm512_setzero_ps();
    }
    for (int p = 0; p < k; ++p) {
        const __m512 b0 = _mm512_load_ps(b);
        const __m512 b1 = _mm512_load_ps(b + 16);
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) {
            const __m512 av = _mm512_set1_ps(a[i]);
            left[i] = _mm512_fmadd_ps(av, b0, left[i]);
            right[i] = _mm512_fmadd_ps(av, b1, right[i]);
        }
        a += 8;
        b += 32;
    }
    for (int i = 0; i < 8; ++i) {
        float* row = c + (size_t)i * ldc;
        _mm512_storeu_ps(row, left[i]);
        _mm512_storeu_ps(row + 16, right[i]);
    }
}
typedef void (*cob_sgemm_x86_tile)(int, const float*, const float*, float*, int, int);

/* Only the final row or column tile needs a temporary. No vector read or
   write may extend into a caller's row padding. */
static void cob_sgemm_x86_edge(cob_sgemm_x86_tile tile, int k,
    const float* a, const float* b, float* c, int ldc, int rows, int cols,
    int nr, int resume)
{
    _Alignas(64) float edge[8 * 32] = {0};
    if (resume) {
        for (int i = 0; i < rows; ++i) {
            memcpy(edge + (size_t)i * nr, c + (size_t)i * ldc, (size_t)cols * sizeof(float));
        }
    }
    tile(k, a, b, edge, nr, resume);
    for (int i = 0; i < rows; ++i) {
        memcpy(c + (size_t)i * ldc, edge + (size_t)i * nr, (size_t)cols * sizeof(float));
    }
}

static void cob_sgemm_x86_pack_b(float* dst, const float* b, int ldb,
    int k, int n, int nr)
{
    for (int j = 0; j < n; j += nr) {
        const int cols = cob_min_i32(nr, n - j);
        for (int p = 0; p < k; ++p) {
            memcpy(dst, b + (size_t)p * ldb + j, (size_t)cols * sizeof(float));
            if (cols < nr) {
                memset(dst + cols, 0, (size_t)(nr - cols) * sizeof(float));
            }
            dst += nr;
        }
    }
}

static void cob_sgemm_x86_pack_a(float* dst, const float* a, int lda,
    int m, int k, int mr)
{
    for (int i = 0; i < m; i += mr) {
        const int rows = cob_min_i32(mr, m - i);
        for (int p = 0; p < k; ++p) {
            for (int r = 0; r < rows; ++r) {
                dst[r] = a[(size_t)(i + r) * lda + p];
            }
            for (int r = rows; r < mr; ++r) {
                dst[r] = 0;
            }
            dst += mr;
        }
    }
}

/* One row needs no panel packing. Four B rows are streamed while each
   output vector stays in a register, in increasing K order. */
__attribute__((target("avx2,fma")))
static void cob_sgemm_row_avx2(int n, int k, const float* a, const float* b,
    int ldb, float* restrict c)
{
    memset(c, 0, (size_t)n * sizeof(float));
    int p = 0;
    for (; k - p >= 4; p += 4) {
        const float* b0 = b + (size_t)p * ldb;
        const float* b1 = b0 + ldb;
        const float* b2 = b1 + ldb;
        const float* b3 = b2 + ldb;
        const __m256 a0 = _mm256_set1_ps(a[p]);
        const __m256 a1 = _mm256_set1_ps(a[p + 1]);
        const __m256 a2 = _mm256_set1_ps(a[p + 2]);
        const __m256 a3 = _mm256_set1_ps(a[p + 3]);
        int j = 0;
#pragma GCC unroll 4
        for (; n - j >= 8; j += 8) {
            __m256 acc = _mm256_loadu_ps(c + j);
            acc = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b0 + j), acc);
            acc = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b1 + j), acc);
            acc = _mm256_fmadd_ps(a2, _mm256_loadu_ps(b2 + j), acc);
            acc = _mm256_fmadd_ps(a3, _mm256_loadu_ps(b3 + j), acc);
            _mm256_storeu_ps(c + j, acc);
        }
        for (; j < n; ++j) {
            float acc = __builtin_fmaf(a[p], b0[j], c[j]);
            acc = __builtin_fmaf(a[p + 1], b1[j], acc);
            acc = __builtin_fmaf(a[p + 2], b2[j], acc);
            c[j] = __builtin_fmaf(a[p + 3], b3[j], acc);
        }
    }
    for (; p < k; ++p) {
        const float* row = b + (size_t)p * ldb;
        const __m256 av = _mm256_set1_ps(a[p]);
        int j = 0;
        for (; n - j >= 8; j += 8) {
            const __m256 acc = _mm256_fmadd_ps(av, _mm256_loadu_ps(row + j), _mm256_loadu_ps(c + j));
            _mm256_storeu_ps(c + j, acc);
        }
        for (; j < n; ++j) {
            c[j] = __builtin_fmaf(a[p], row[j], c[j]);
        }
    }
}

static int cob_sgemm_one_shot_x86(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if ((m != 1 && m < 6) || n < 16 || k < 16 || !__builtin_cpu_supports("fma")) {
        return 0;
    }
    const size_t c_count = (size_t)(m - 1) * ldc + n;
    if (cob_f32_ranges_overlap(c, c_count, a, (size_t)(m - 1) * lda + k) ||
        cob_f32_ranges_overlap(c, c_count, b, (size_t)(k - 1) * ldb + n)) {
        return 0;
    }
    if (m == 1) {
        if (!__builtin_cpu_supports("avx2")) {
            return 0;
        }
        cob_sgemm_row_avx2(n, k, a, b, ldb, c);
        return 1;
    }
    int mr, nr, mc;
    cob_sgemm_x86_tile tile;
#if !defined(COB_DISABLE_X86_AVX512)
    if (__builtin_cpu_supports("avx512f")) {
        mr = 8; nr = 32; mc = 128;
        tile = cob_sgemm_tile_avx512;
    } else
#endif
    if (__builtin_cpu_supports("avx2")) {
        mr = 6; nr = 16; mc = 120;
        tile = cob_sgemm_tile_avx2;
    } else {
        return 0;
    }
    const int kc = cob_min_i32(k, 256);
    const int nc = cob_min_i32(n, 256);
    const int packed_n = (nc + nr - 1) / nr * nr;
    const int packed_m = (cob_min_i32(m, mc) + mr - 1) / mr * mr;
    float* pack = cob_aligned_alloc(64, (size_t)(packed_n + packed_m) * kc * sizeof(float));
    if (pack == NULL) {
        return 0;
    }
    float* pa = pack + (size_t)packed_n * kc;
    for (int j = 0; j < n;) {
        const int nb = cob_min_i32(nc, n - j);
        for (int p = 0; p < k;) {
            const int kb = cob_min_i32(kc, k - p);
            cob_sgemm_x86_pack_b(pack, b + (size_t)p * ldb + j, ldb, kb, nb, nr);
            for (int i = 0; i < m;) {
                const int mb = cob_min_i32(mc, m - i);
                cob_sgemm_x86_pack_a(pa, a + (size_t)i * lda + p, lda, mb, kb, mr);
                for (int col = 0; col < nb; col += nr) {
                    const float* bp = pack + (size_t)col * kb;
                    const int cols = cob_min_i32(nr, nb - col);
                    for (int row = 0; row < mb; row += mr) {
                        const int rows = cob_min_i32(mr, mb - row);
                        float* ct = c + (size_t)(i + row) * ldc + j + col;
                        const float* ap = pa + (size_t)row * kb;
                        if (rows == mr && cols == nr) {
                            tile(kb, ap, bp, ct, ldc, p != 0);
                        } else {
                            cob_sgemm_x86_edge(tile, kb, ap, bp, ct, ldc, rows, cols, nr, p != 0);
                        }
                    }
                }
                i += mb;
            }
            p += kb;
        }
        j += nb;
    }
    free(pack);
    return 1;
}
