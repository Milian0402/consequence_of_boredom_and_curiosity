#if defined(__linux__) && ((defined(COB_ENABLE_MKL_SEQUENTIAL_LEAF) && COB_ENABLE_MKL_SEQUENTIAL_LEAF) || \
    (defined(COB_ENABLE_ARMPL_SEQUENTIAL_LEAF) && COB_ENABLE_ARMPL_SEQUENTIAL_LEAF))
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

/* The kernel fragments below share this translation unit so the compiler can
   inline across dispatch, packing and tile loops. The public one-shot entry
   is at the end of the file. See docs/kernels.md for the dispatch order. */
#include "cob_gemm.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(COB_DISABLE_X86_SIMD)
#include <immintrin.h>
#define COB_USE_X86_SIMD 1
#endif

#if defined(__APPLE__) && defined(__aarch64__) && !defined(COB_DISABLE_APPLE_AMX)
#define COB_USE_APPLE_AMX 1
#endif

#if defined(COB_USE_NEON) || defined(COB_USE_APPLE_AMX)
#include <arm_neon.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__) && !defined(COB_DISABLE_APPLE_SME)
#if defined(__has_include)
#if __has_include(<arm_sme.h>)
#define COB_USE_APPLE_SME 1
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif
#endif
#endif

enum {
    COB_SGEMM_AMX_MR = 32,
    COB_SGEMM_AMX_NR = 32
};

#ifndef COB_SGEMM_AMX_MC
#define COB_SGEMM_AMX_MC 384
#endif

#ifndef COB_SGEMM_AMX_PACKED_LARGE_MC
#define COB_SGEMM_AMX_PACKED_LARGE_MC 512
#endif

#ifndef COB_SGEMM_SME_DIRECT_MC
#define COB_SGEMM_SME_DIRECT_MC 256
#endif

#ifndef COB_SGEMM_AMX_STRIDED_B_MAX_N
#define COB_SGEMM_AMX_STRIDED_B_MAX_N 832
#endif

#ifndef COB_SGEMM_AMX_STRIDED_B_EXTRA_N
#define COB_SGEMM_AMX_STRIDED_B_EXTRA_N 960
#endif

#ifndef COB_SGEMM_AMX_STRIDED_B_EXTRA_N2
#define COB_SGEMM_AMX_STRIDED_B_EXTRA_N2 1088
#endif

#ifndef COB_SGEMM_AMX_STRIDED_B_EXTRA_N3
#define COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 1152
#endif

#ifndef COB_SGEMM_AMX_STRIDED_B_EXTRA_N4
#define COB_SGEMM_AMX_STRIDED_B_EXTRA_N4 1216
#endif

/* Direct source-B loads are slower for this power-of-two row stride; packed B avoids the conflict. */
#ifndef COB_SGEMM_AMX_STRIDED_B_CONFLICT_LDB
#define COB_SGEMM_AMX_STRIDED_B_CONFLICT_LDB 512
#endif

#ifndef COB_SGEMM_SKINNY_SME_KC
#define COB_SGEMM_SKINNY_SME_KC 512
#endif

#ifndef COB_SGEMM_SKINNY_SME_LARGE_KC
#define COB_SGEMM_SKINNY_SME_LARGE_KC 1024
#endif

#ifndef COB_SGEMM_M64_SME_REUSE_NC
#define COB_SGEMM_M64_SME_REUSE_NC 512
#endif

#ifndef COB_SGEMM_M64_SME_LONG_WIDE_NC
#define COB_SGEMM_M64_SME_LONG_WIDE_NC 256
#endif

#ifndef COB_SGEMM_M64_SME_SUBPANEL
#define COB_SGEMM_M64_SME_SUBPANEL 1
#endif

#ifndef COB_SGEMM_M64_SME_SUBPANEL_KC
#define COB_SGEMM_M64_SME_SUBPANEL_KC 512
#endif

#if COB_SGEMM_M64_SME_SUBPANEL != 0 && COB_SGEMM_M64_SME_SUBPANEL != 1
#error "COB_SGEMM_M64_SME_SUBPANEL must be 0 or 1"
#endif

#if COB_SGEMM_M64_SME_SUBPANEL_KC <= 0
#error "COB_SGEMM_M64_SME_SUBPANEL_KC must be positive"
#endif

#ifndef COB_SGEMM_M512_SME_REUSE_NC
#define COB_SGEMM_M512_SME_REUSE_NC 256
#endif

#ifndef COB_SGEMM_M512_SME_REUSE_KC
#define COB_SGEMM_M512_SME_REUSE_KC 1024
#endif

#ifndef COB_SGEMM_M768_2048_SME_REUSE_NC
#define COB_SGEMM_M768_2048_SME_REUSE_NC 256
#endif

#ifndef COB_SGEMM_M768_2048_SME_REUSE_KC
#define COB_SGEMM_M768_2048_SME_REUSE_KC 1024
#endif

#ifndef COB_SGEMM_M64_SME_LONG_N_K512_MIN_N
#define COB_SGEMM_M64_SME_LONG_N_K512_MIN_N 4096
#endif

#ifndef COB_SGEMM_M96_128_SME_REUSE_K512_MIN_N
#define COB_SGEMM_M96_128_SME_REUSE_K512_MIN_N 4096
#endif

#ifndef COB_SGEMM_M96_128_SME_REUSE_K1024_MIN_N
#define COB_SGEMM_M96_128_SME_REUSE_K1024_MIN_N 4096
#endif

#ifndef COB_SGEMM_M64_SME_WIDE_KC
#define COB_SGEMM_M64_SME_WIDE_KC 1024
#endif

#ifndef COB_SGEMM_M64_SME_WIDE_K1536_KC
#define COB_SGEMM_M64_SME_WIDE_K1536_KC 1536
#endif

#ifndef COB_SGEMM_M64_SME_WIDE_LARGE_KC
#define COB_SGEMM_M64_SME_WIDE_LARGE_KC 1280
#endif

#ifndef COB_SGEMM_SME_DIRECT_MAX_N
#define COB_SGEMM_SME_DIRECT_MAX_N 1216
#endif

#ifndef COB_SGEMM_SME_DIRECT_EXTRA_N_MIN
#define COB_SGEMM_SME_DIRECT_EXTRA_N_MIN 1280
#endif

#ifndef COB_SGEMM_SME_DIRECT_EXTRA_N_MAX
#define COB_SGEMM_SME_DIRECT_EXTRA_N_MAX 1472
#endif

#ifndef COB_SGEMM_SME_PACKED_MAX_N
#define COB_SGEMM_SME_PACKED_MAX_N 1152
#endif

#ifndef COB_SGEMM_PACK_B_PREFETCH_DISTANCE
#define COB_SGEMM_PACK_B_PREFETCH_DISTANCE 64
#endif

#ifndef COB_SGEMM_M64_SME_B_PREFETCH_DISTANCE
#define COB_SGEMM_M64_SME_B_PREFETCH_DISTANCE 32
#endif

#ifndef COB_SGEMM_M64_SME_PACK_B_PREFETCH_DISTANCE
#define COB_SGEMM_M64_SME_PACK_B_PREFETCH_DISTANCE 16
#endif

#ifndef COB_SGEMM_M64_SME_DIRECT_NC
#define COB_SGEMM_M64_SME_DIRECT_NC 1024
#endif

#ifndef COB_SGEMM_STRASSEN1
#define COB_SGEMM_STRASSEN1 1
#endif

#if COB_SGEMM_STRASSEN1 != 0 && COB_SGEMM_STRASSEN1 != 1
#error "COB_SGEMM_STRASSEN1 must be 0 or 1"
#endif

/* Dispatch defaults are independent for the Apple SME, AVX and Arm NEON
   kernels. The portable Strassen schedule requires a separate opt-in. */
#if defined(COB_USE_APPLE_AMX) && defined(COB_USE_APPLE_SME)
#if defined(COB_WITH_STRASSEN_SME_LEAF)
#define COB_USE_SME_FEW_ROWS 1
#define COB_DEFAULT_SKINNY_MAX_ROWS 16
#else
#define COB_DEFAULT_SKINNY_MAX_ROWS 3
#endif
#define COB_DEFAULT_RECTANGULAR_STRASSEN 1
#elif defined(COB_USE_X86_SIMD)
#define COB_DEFAULT_SKINNY_MAX_ROWS 8
#define COB_DEFAULT_RECTANGULAR_STRASSEN 1
#elif defined(COB_USE_NEON) && defined(__aarch64__) && !defined(COB_USE_APPLE_AMX)
#define COB_DEFAULT_SKINNY_MAX_ROWS 8
#define COB_DEFAULT_RECTANGULAR_STRASSEN 1
#else
#define COB_DEFAULT_SKINNY_MAX_ROWS 0
#define COB_DEFAULT_RECTANGULAR_STRASSEN 0
#endif

#ifndef COB_SKINNY_GEMM_MAX_ROWS
#define COB_SKINNY_GEMM_MAX_ROWS COB_DEFAULT_SKINNY_MAX_ROWS
#endif
#if defined(COB_USE_SME_FEW_ROWS)
#define COB_SKINNY_ROW_LIMIT 16
#define COB_SKINNY_MIN_ROWS 1
#else
#define COB_SKINNY_ROW_LIMIT 8
#define COB_SKINNY_MIN_ROWS 2
#endif
#if COB_SKINNY_GEMM_MAX_ROWS != 0 && (COB_SKINNY_GEMM_MAX_ROWS < 2 || COB_SKINNY_GEMM_MAX_ROWS > COB_SKINNY_ROW_LIMIT)
#error "COB_SKINNY_GEMM_MAX_ROWS is outside the supported range"
#endif
#ifndef COB_ENABLE_SKINNY_GEMM
#define COB_ENABLE_SKINNY_GEMM (COB_SKINNY_GEMM_MAX_ROWS >= 2)
#endif
#ifndef COB_ENABLE_RECTANGULAR_STRASSEN
#define COB_ENABLE_RECTANGULAR_STRASSEN COB_DEFAULT_RECTANGULAR_STRASSEN
#endif
#if COB_ENABLE_SKINNY_GEMM && (defined(COB_USE_X86_SIMD) || \
    (defined(COB_USE_NEON) && defined(__aarch64__)))
#define COB_USE_SKINNY_GEMM 1
#endif

/* The second level is an opt-in Linux experiment for native exact squares. */
#ifndef COB_ENABLE_RECURSIVE_STRASSEN
#define COB_ENABLE_RECURSIVE_STRASSEN 0
#endif

/* Experimental one-level schedule for native 64-bit x86 and Arm kernels. */
#if defined(COB_ENABLE_PORTABLE_STRASSEN) && COB_ENABLE_PORTABLE_STRASSEN && \
    !defined(COB_USE_APPLE_AMX) && (defined(COB_USE_X86_SIMD) || \
    (defined(COB_USE_NEON) && defined(__aarch64__)))
#define COB_USE_PORTABLE_STRASSEN 1
#ifndef COB_PORTABLE_STRASSEN_MIN_DIM
#define COB_PORTABLE_STRASSEN_MIN_DIM_DEFAULTED 1
#define COB_PORTABLE_STRASSEN_MIN_DIM 1536
#endif
#if COB_PORTABLE_STRASSEN_MIN_DIM <= 0
#error "COB_PORTABLE_STRASSEN_MIN_DIM must be positive"
#endif
#endif

#ifndef COB_SGEMM_STRASSEN1_MIN_DIM
#define COB_SGEMM_STRASSEN1_MIN_DIM 6144
#define COB_SGEMM_STRASSEN1_MIN_DIM_DEFAULTED 1
#endif

#if COB_SGEMM_STRASSEN1_MIN_DIM <= 0
#error "COB_SGEMM_STRASSEN1_MIN_DIM must be positive"
#endif

#ifndef COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM
#define COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM_DEFAULTED 1
#if defined(COB_SGEMM_STRASSEN1_MIN_DIM_DEFAULTED)
#define COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM 5632
#else
#define COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM COB_SGEMM_STRASSEN1_MIN_DIM
#endif
#endif

#if COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM <= 0
#error "COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM must be positive"
#endif

#if defined(COB_ENABLE_HK15) && COB_ENABLE_HK15
#define COB_USE_HK15 1
static void cob_sgemm_rowmajor_base(int, int, int, const float*, int,
    const float*, int, float*, int);
#else
#define cob_sgemm_rowmajor_base cob_sgemm_rowmajor
#endif

static int cob_min_i32(int a, int b)
{
    return a < b ? a : b;
}

static void* cob_aligned_alloc(size_t alignment, size_t size)
{
    void* ptr = NULL;
    if (size == 0) {
        return NULL;
    }
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
}

static int cob_sgemm_pack_nr(void)
{
#if defined(COB_USE_APPLE_AMX)
    return COB_SGEMM_AMX_NR;
#else
    return COB_SGEMM_NR;
#endif
}

static int cob_sgemm_pack_mr(void)
{
#if defined(COB_USE_APPLE_AMX)
    return COB_SGEMM_AMX_MR;
#else
    return COB_SGEMM_MR;
#endif
}

#include "cob_apple_shapes.inc"

static void cob_sgemm_pack_a_generic(
    float* packed,
    int mr_pack,
    int rows,
    int k,
    const float* a,
    int lda)
{
    for (int p = 0; p < k; ++p) {
        float* dst = packed + (size_t)p * (size_t)mr_pack;
        for (int i = 0; i < mr_pack; ++i) {
            dst[i] = i < rows ? a[(size_t)i * (size_t)lda + p] : 0.0f;
        }
    }
}

#if defined(COB_USE_APPLE_AMX)
#include "cob_amx_tiles.inc"

#if defined(COB_USE_APPLE_SME)
#include "cob_sme_panels.inc"
#endif
#endif

void cob_sgemm_ref_rowmajor(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    if (m <= 0 || n <= 0 || k <= 0 || a == NULL || b == NULL || c == NULL) {
        return;
    }

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += a[i * lda + p] * b[p * ldb + j];
            }
            c[i * ldc + j] = sum;
        }
    }
}

int cob_sgemm_pack_b(
    cob_packed_b_f32* packed,
    int k,
    int n,
    const float* b,
    int ldb)
{
    if (packed == NULL) {
        return -1;
    }

    packed->k = 0;
    packed->n = 0;
    packed->nr = cob_sgemm_pack_nr();
    packed->bytes = 0;
    packed->data = NULL;

    if (k <= 0 || n <= 0 || b == NULL || ldb < n) {
        return -1;
    }

    const int nr_pack = cob_sgemm_pack_nr();
    const int panels = (n + nr_pack - 1) / nr_pack;
    const size_t count = (size_t)panels * (size_t)k * (size_t)nr_pack;
    const size_t bytes = count * sizeof(float);
    const size_t alignment = nr_pack == COB_SGEMM_AMX_NR ? 128 : 64;
    float* data = (float*)cob_aligned_alloc(alignment, bytes);
    if (data == NULL) {
        return -1;
    }

#if defined(COB_USE_APPLE_AMX)
    if (nr_pack == COB_SGEMM_AMX_NR) {
        for (int panel = 0; panel < panels; ++panel) {
            const int col0 = panel * nr_pack;
            const int nr = cob_min_i32(nr_pack, n - col0);
            float* dst_panel = data + (size_t)panel * (size_t)k * (size_t)nr_pack;
            if (nr == COB_SGEMM_AMX_NR) {
                cob_sgemm_pack_b32_panel_full(dst_panel, k, b + col0, ldb);
            } else {
                cob_sgemm_pack_b32_panel_partial(dst_panel, k, b + col0, ldb, nr);
            }
        }

        packed->k = k;
        packed->n = n;
        packed->nr = nr_pack;
        packed->bytes = bytes;
        packed->data = data;
        return 0;
    }
#endif

    for (int panel = 0; panel < panels; ++panel) {
        const int col0 = panel * nr_pack;
        float* dst_panel = data + (size_t)panel * (size_t)k * (size_t)nr_pack;

        for (int p = 0; p < k; ++p) {
            float* dst = dst_panel + (size_t)p * (size_t)nr_pack;
            for (int j = 0; j < nr_pack; ++j) {
                const int col = col0 + j;
                dst[j] = col < n ? b[p * ldb + col] : 0.0f;
            }
        }
    }

    packed->k = k;
    packed->n = n;
    packed->nr = nr_pack;
    packed->bytes = bytes;
    packed->data = data;
    return 0;
}

int cob_sgemm_pack_a(
    cob_packed_a_f32* packed,
    int m,
    int k,
    const float* a,
    int lda)
{
    if (packed == NULL) {
        return -1;
    }

    packed->m = 0;
    packed->k = 0;
    packed->mr = cob_sgemm_pack_mr();
    packed->bytes = 0;
    packed->data = NULL;

    if (m <= 0 || k <= 0 || a == NULL || lda < k) {
        return -1;
    }

    const int mr_pack = cob_sgemm_pack_mr();
    const int panels = (m + mr_pack - 1) / mr_pack;
    const size_t count = (size_t)panels * (size_t)k * (size_t)mr_pack;
    const size_t bytes = count * sizeof(float);
    const size_t alignment = mr_pack == COB_SGEMM_AMX_MR ? 128 : 64;
    float* data = (float*)cob_aligned_alloc(alignment, bytes);
    if (data == NULL) {
        return -1;
    }

#if defined(COB_USE_APPLE_AMX)
    const int use_amx_pack = mr_pack == COB_SGEMM_AMX_MR;
    if (use_amx_pack) {
        cob_amx_set();
    }
#endif
    for (int panel = 0; panel < panels; ++panel) {
        const int row0 = panel * mr_pack;
        const int rows = cob_min_i32(mr_pack, m - row0);
        float* dst_panel = data + (size_t)panel * (size_t)k * (size_t)mr_pack;
#if defined(COB_USE_APPLE_AMX)
        if (mr_pack == COB_SGEMM_AMX_MR && rows == COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_full(dst_panel, k, a + (size_t)row0 * (size_t)lda, lda);
        } else if (mr_pack == COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_partial(dst_panel, k, a + (size_t)row0 * (size_t)lda, lda, rows);
        } else
#endif
        {
            cob_sgemm_pack_a_generic(
                dst_panel,
                mr_pack,
                rows,
                k,
                a + (size_t)row0 * (size_t)lda,
                lda);
        }
    }
#if defined(COB_USE_APPLE_AMX)
    if (use_amx_pack) {
        cob_amx_clr();
    }
#endif

    packed->m = m;
    packed->k = k;
    packed->mr = mr_pack;
    packed->bytes = bytes;
    packed->data = data;
    return 0;
}

void cob_sgemm_free_packed_b(cob_packed_b_f32* packed)
{
    if (packed == NULL) {
        return;
    }

    free(packed->data);
    packed->k = 0;
    packed->n = 0;
    packed->nr = cob_sgemm_pack_nr();
    packed->bytes = 0;
    packed->data = NULL;
}

void cob_sgemm_free_packed_a(cob_packed_a_f32* packed)
{
    if (packed == NULL) {
        return;
    }

    free(packed->data);
    packed->m = 0;
    packed->k = 0;
    packed->mr = cob_sgemm_pack_mr();
    packed->bytes = 0;
    packed->data = NULL;
}

static void cob_sgemm_tile_scalar_packed_b(
    int mr,
    int nr,
    int k,
    const float* a,
    int lda,
    const float* packed_b,
    int packed_nr,
    float* c,
    int ldc)
{
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nr; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += a[i * lda + p] * packed_b[(size_t)p * (size_t)packed_nr + j];
            }
            c[i * ldc + j] = sum;
        }
    }
}

#if defined(COB_USE_X86_SIMD) || defined(COB_USE_NEON) || defined(COB_USE_APPLE_AMX) || defined(COB_USE_HK15)
static int cob_f32_ranges_overlap(const float* x, size_t nx, const float* y, size_t ny)
{
    const uintptr_t px = (uintptr_t)x;
    const uintptr_t py = (uintptr_t)y;
    return px <= py ? py - px < nx * sizeof(float) : px - py < ny * sizeof(float);
}
#endif

#if defined(COB_USE_NEON) || defined(COB_USE_APPLE_AMX)
/* Fuse four consecutive K updates while streaming each B row in order. */
static void cob_sgemm_vector_matrix(
    int n, int k, const float* a, const float* b, int ldb, float* restrict c)
{
    memset(c, 0, (size_t)n * sizeof(float));
    int p = 0;
    for (; k - p >= 4; p += 4) {
        const float* b0 = b + (size_t)p * ldb;
        const float* b1 = b0 + ldb;
        const float* b2 = b1 + ldb;
        const float* b3 = b2 + ldb;
        const float a0 = a[p], a1 = a[p + 1], a2 = a[p + 2], a3 = a[p + 3];
        for (int j = 0; j < n; ++j) {
            float sum = c[j];
            sum += a0 * b0[j];
            sum += a1 * b1[j];
            sum += a2 * b2[j];
            sum += a3 * b3[j];
            c[j] = sum;
        }
    }
    for (; p < k; ++p) {
        const float* bp = b + (size_t)p * ldb;
        for (int j = 0; j < n; ++j) {
            c[j] += a[p] * bp[j];
        }
    }
}
#endif

#include "cob_packed_fallback.inc"

#if defined(COB_USE_APPLE_AMX)
#include "cob_amx_panels.inc"
#endif

#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
extern int cob_sme_reuse(size_t, size_t, size_t, const float *, size_t, const float *, float *,
                         size_t, float *, size_t, size_t);

/* Packing rounds each panel up to 32 even for a leading submatrix.
   Validate the requested span before either SME or the older fallback
   can read a 32-wide descriptor. Both inputs retain their original K. */
static int cob_short_panel(int count, int k, int width, size_t bytes)
{
    return width == 32 && bytes / sizeof(float) < (((size_t)count + 31) & ~(size_t)31) * k;
}

static int cob_reuse_candidate(int m, int n, int k, int ldc, int unaligned, int both)
{
    if (m < 16 || n < 16 || k < 16) return 0;
    /* AMX needs a temporary row for unaligned stores and incomplete
       16-column groups. The streaming stores can be predicated directly.
       For packed B, also avoid the partial-panel A packing loop. */
    const int partial = (m | n) & 31;
    if (unaligned || ldc % 16 || n % 16 || (!both && partial && n >= 32))
        return cob_apple_sme2p1_available();
    /* Long K panels are costly to reread. With two packed inputs
       the tall case has no transpose cost. With B alone, reuse a
       smaller A block across all columns of a wide product. */
    if (k > 2048 && m >= (both ? 512 : 1024) && n >= 64 && (size_t)m >= 2 * (size_t)n)
        return cob_apple_sme2p1_available();
    if (!both && k > 2048 && m >= 128 && m <= 256 && n >= 1024)
        return cob_apple_sme2p1_available();
    return 0;
}

static int cob_try_reuse(int m, int n, int k, const float *a, int lda, const cob_packed_a_f32 *pa,
                         const cob_packed_b_f32 *pb, float *c, int ldc)
{
    if (pb->nr != 32 || (pa && pa->mr != 32) ||
        !cob_reuse_candidate(m, n, k, ldc, (uintptr_t)c % 64 != 0, pa != NULL))
        return 0;

    const size_t rows = ((size_t)m + 31) / 32 * 32;
    const size_t cols = ((size_t)n + 31) / 32 * 32;
    const size_t count = (size_t)(m - 1) * ldc + n;
    if (cob_f32_ranges_overlap(c, count, pb->data, cols * k) ||
        cob_f32_ranges_overlap(c, count, a, pa ? rows * k : (size_t)(m - 1) * lda + k))
        return 0;

    /* A packed A requires no scratch. Otherwise use at most 2 MiB. */
    const size_t mc = rows < 128 ? rows : 128;
    const size_t kc = k < 4096 ? k : 4096;
    float *work = NULL;
    if (!pa) {
        work = cob_aligned_alloc(128, mc * kc * sizeof(float));
        if (!work) return 0;
    }
    const int ok = cob_sme_reuse(m, n, k, a, lda, pb->data, c, ldc, work, mc, kc);
    if (work) free(work);
    return ok;
}
#endif

void cob_sgemm_rowmajor_packed_b(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
#if defined(COB_USE_APPLE_AMX)
    if (m > 0 && n > 0 && k > 0 && a != NULL && packed_b != NULL && c != NULL &&
        packed_b->data != NULL && packed_b->k == k && packed_b->n >= n &&
        lda >= k && ldc >= n) {
#if defined(COB_USE_APPLE_SME)
#if defined(COB_WITH_STRASSEN_SME_LEAF)
        if (cob_short_panel(n, k, packed_b->nr, packed_b->bytes)) return;
        if (cob_try_reuse(m, n, k, a, lda, NULL, packed_b, c, ldc)) return;
#endif
        if (cob_sgemm_rowmajor_sme_from_packed_b32(m, n, k, a, lda, packed_b, c, ldc)) {
            return;
        }
#endif
        if (cob_sgemm_rowmajor_amx_from_packed_b32(m, n, k, a, lda, packed_b, c, ldc) ||
            cob_sgemm_rowmajor_amx_from_packed_b8(m, n, k, a, lda, packed_b, c, ldc)) {
            return;
        }
    }
#endif

    cob_sgemm_rowmajor_packed_b_fallback(m, n, k, a, lda, packed_b, c, ldc);
}

void cob_sgemm_rowmajor_packed_ab(
    int m,
    int n,
    int k,
    const cob_packed_a_f32* packed_a,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
#if defined(COB_USE_APPLE_AMX)
    if (m > 0 && n > 0 && k > 0 && packed_a != NULL && packed_b != NULL && c != NULL &&
        packed_a->data != NULL && packed_b->data != NULL && packed_a->k == k &&
        packed_b->k == k && packed_a->m >= m && packed_b->n >= n && ldc >= n) {
#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME)
        if (cob_short_panel(m, k, packed_a->mr, packed_a->bytes) ||
            cob_short_panel(n, k, packed_b->nr, packed_b->bytes)) return;
        if (cob_try_reuse(m, n, k, packed_a->data, 0, packed_a, packed_b, c, ldc)) return;
#endif
        if (cob_sgemm_rowmajor_amx_from_packed_ab32(m, n, k, packed_a, packed_b, c, ldc)) {
            return;
        }
    }
#endif

    cob_sgemm_rowmajor_packed_ab_fallback(m, n, k, packed_a, packed_b, c, ldc);
}

#if defined(COB_USE_X86_SIMD)

#include "cob_x86_tiles.inc"

#endif

#if defined(__linux__) && defined(COB_USE_X86_SIMD) && \
    defined(COB_ENABLE_X86_MEDIUM_ROUTE) && COB_ENABLE_X86_MEDIUM_ROUTE
#define COB_USE_SCOPED_X86_MEDIUM 1
#endif

#if defined(COB_USE_PORTABLE_STRASSEN) && defined(__linux__) && \
    (defined(COB_USE_X86_SIMD) || (defined(COB_USE_NEON) && defined(__aarch64__)))
#define COB_USE_NATIVE_PANELS 1
#endif
#if defined(COB_USE_NATIVE_PANELS) || defined(COB_USE_SCOPED_X86_MEDIUM)
#include "cob_blocked_leaf.inc"
#endif
#if defined(COB_USE_NATIVE_PANELS)
#include "cob_short_axes.inc"
#include "cob_few_row_panel.inc"
#if defined(COB_USE_X86_SIMD) && ((defined(__AVX2__) && defined(__FMA__)) || \
    (defined(__AVX512F__) && !defined(COB_DISABLE_X86_AVX512)))
#define COB_USE_SMALL_X86 1
#include "cob_small_x86.inc"
#endif
#endif

#if defined(COB_ENABLE_X86_STREAM_B) && COB_ENABLE_X86_STREAM_B && defined(COB_USE_X86_SIMD) && defined(__linux__)
#define COB_USE_X86_STREAM_B 1
#include "cob_stream_b_dispatch.inc"
#endif

static void cob_sgemm_rowmajor_fallback(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    if (m <= 0 || n <= 0 || k <= 0 || a == NULL || b == NULL || c == NULL ||
        lda < k || ldb < n || ldc < n) {
        return;
    }

#if defined(COB_USE_NATIVE_PANELS)
    if (cob_sgemm_one_shot_blocked(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif

#if defined(COB_USE_X86_SIMD)
    if (cob_sgemm_one_shot_x86(m, n, k, a, lda, b, ldb, c, ldc)) {
        return;
    }
#endif

    cob_packed_b_f32 packed_b;
    if (cob_sgemm_pack_b(&packed_b, k, n, b, ldb) != 0) {
        cob_sgemm_ref_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
        return;
    }

#if defined(COB_USE_NEON) && !defined(COB_USE_APPLE_AMX)
    if (packed_b.nr == 8 && (m % 8 != 0 || n % 8 != 0) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, b, (size_t)(k - 1) * ldb + n)) {
        cob_sgemm_neon_ragged(m, n, k, a, lda, &packed_b, c, ldc);
        cob_sgemm_free_packed_b(&packed_b);
        return;
    }
#endif
    cob_sgemm_rowmajor_packed_b_fallback(m, n, k, a, lda, &packed_b, c, ldc);
    cob_sgemm_free_packed_b(&packed_b);
}

#if defined(COB_USE_APPLE_AMX)
/* Each lane accumulates an independent dot in the original K order. */
static inline float32x4_t cob_sgemm_dot_four_rows(float32x4_t sums,
    const float* a, size_t lda, float32x4_t bv)
{
    const float32x4_t a0 = vld1q_f32(a);
    const float32x4_t a1 = vld1q_f32(a + lda);
    const float32x4_t a2 = vld1q_f32(a + 2 * lda);
    const float32x4_t a3 = vld1q_f32(a + 3 * lda);
    const float32x4x2_t ab01 = vtrnq_f32(a0, a1);
    const float32x4x2_t ab23 = vtrnq_f32(a2, a3);
    const float32x4_t col0 = vcombine_f32(vget_low_f32(ab01.val[0]), vget_low_f32(ab23.val[0]));
    const float32x4_t col1 = vcombine_f32(vget_low_f32(ab01.val[1]), vget_low_f32(ab23.val[1]));
    const float32x4_t col2 = vcombine_f32(vget_high_f32(ab01.val[0]), vget_high_f32(ab23.val[0]));
    const float32x4_t col3 = vcombine_f32(vget_high_f32(ab01.val[1]), vget_high_f32(ab23.val[1]));
    sums = vfmaq_laneq_f32(sums, col0, bv, 0);
    sums = vfmaq_laneq_f32(sums, col1, bv, 1);
    sums = vfmaq_laneq_f32(sums, col2, bv, 2);
    return vfmaq_laneq_f32(sums, col3, bv, 3);
}

static void cob_sgemm_matrix_vector(
    int m, int k, const float* a, int lda, const float* b, float* restrict c, int ldc)
{
    int i = 0;
    for (; m - i >= 16; i += 16) {
        const float* ai = a + (size_t)i * lda;
        float32x4_t sums[4] = {0};
        int p = 0;
        for (; k - p >= 4; p += 4) {
            const float32x4_t bv = vld1q_f32(b + p);
            for (int g = 0; g < 4; ++g) {
                sums[g] = cob_sgemm_dot_four_rows(sums[g], ai + (size_t)(4 * g) * lda + p, lda, bv);
            }
        }
        float tail[16];
        for (int g = 0; g < 4; ++g) {
            vst1q_f32(tail + 4 * g, sums[g]);
        }
        for (int j = 0; j < 16; ++j) {
            float sum = tail[j];
            const float* row = ai + (size_t)j * lda;
            for (int q = p; q < k; ++q) {
                sum += row[q] * b[q];
            }
            c[(size_t)(i + j) * ldc] = sum;
        }
    }
    for (; i < m; ++i) {
        const float* ai = a + (size_t)i * lda;
        float sum = 0.0f;
        for (int p = 0; p < k; ++p) {
            sum += ai[p] * b[p];
        }
        c[(size_t)i * ldc] = sum;
    }
}

#include "cob_amx_dispatch.inc"

#endif /* COB_USE_APPLE_AMX */

#if COB_SGEMM_STRASSEN1 && (defined(COB_USE_APPLE_AMX) || defined(COB_USE_PORTABLE_STRASSEN))
static void cob_strassen_linear2(
    float* dst,
    int rows,
    int cols,
    const float* x,
    int ldx,
    const float* y,
    int ldy,
    int y_sign)
{
    for (int i = 0; i < rows; ++i) {
        const float* xr = x + (size_t)i * (size_t)ldx;
        const float* yr = y + (size_t)i * (size_t)ldy;
        float* dr = dst + (size_t)i * (size_t)cols;
        int j = 0;
#if defined(COB_USE_NEON)
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t xv = vld1q_f32(xr + j);
            const float32x4_t yv = vld1q_f32(yr + j);
            vst1q_f32(dr + j, y_sign > 0 ? vaddq_f32(xv, yv) : vsubq_f32(xv, yv));
        }
#endif
        for (; j < cols; ++j) {
            dr[j] = y_sign > 0 ? xr[j] + yr[j] : xr[j] - yr[j];
        }
    }
}

/* Applies M1 to all four C quadrants in one pass. On entry the quadrants
   hold direct-written products: c11 = M4, c12 = M3, c21 = M2. The pass
   reads each product row once and evaluates in the same floating-point
   order as the previous one-merge-per-pass schedule, so the output is
   bit-identical to it. */
static void cob_strassen_merge_m1(
    float* c11,
    float* c12,
    float* c21,
    float* c22,
    int ldc,
    const float* product,
    int rows,
    int cols)
{
    for (int i = 0; i < rows; ++i) {
        const float* pr = product + (size_t)i * (size_t)cols;
        float* r11 = c11 + (size_t)i * (size_t)ldc;
        const float* r12 = c12 + (size_t)i * (size_t)ldc;
        float* r21 = c21 + (size_t)i * (size_t)ldc;
        float* r22 = c22 + (size_t)i * (size_t)ldc;
        int j = 0;
#if defined(COB_USE_NEON)
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t m1 = vld1q_f32(pr + j);
            const float32x4_t m4 = vld1q_f32(r11 + j);
            const float32x4_t m3 = vld1q_f32(r12 + j);
            const float32x4_t m2 = vld1q_f32(r21 + j);
            vst1q_f32(r11 + j, vaddq_f32(m1, m4));
            vst1q_f32(r21 + j, vaddq_f32(m2, m4));
            vst1q_f32(r22 + j, vaddq_f32(vsubq_f32(m1, m2), m3));
        }
#endif
        for (; j < cols; ++j) {
            const float m1 = pr[j];
            const float m4 = r11[j];
            const float m3 = r12[j];
            const float m2 = r21[j];
            r11[j] = m1 + m4;
            r21[j] = m2 + m4;
            r22[j] = (m1 - m2) + m3;
        }
    }
}

/* Applies M5 to both destination quadrants in one pass over the product. */
static void cob_strassen_merge_m5(
    float* c11,
    float* c12,
    int ldc,
    const float* product,
    int rows,
    int cols)
{
    for (int i = 0; i < rows; ++i) {
        const float* pr = product + (size_t)i * (size_t)cols;
        float* r11 = c11 + (size_t)i * (size_t)ldc;
        float* r12 = c12 + (size_t)i * (size_t)ldc;
        int j = 0;
#if defined(COB_USE_NEON)
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t m5 = vld1q_f32(pr + j);
            vst1q_f32(r11 + j, vsubq_f32(vld1q_f32(r11 + j), m5));
            vst1q_f32(r12 + j, vaddq_f32(vld1q_f32(r12 + j), m5));
        }
#endif
        for (; j < cols; ++j) {
            const float m5 = pr[j];
            r11[j] -= m5;
            r12[j] += m5;
        }
    }
}

static void cob_strassen_merge_product(
    float* c,
    int ldc,
    const float* product,
    int rows,
    int cols,
    int operation)
{
    for (int i = 0; i < rows; ++i) {
        float* cr = c + (size_t)i * (size_t)ldc;
        const float* pr = product + (size_t)i * (size_t)cols;
        int j = 0;
#if defined(COB_USE_NEON)
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t pv = vld1q_f32(pr + j);
            if (operation == 0) {
                vst1q_f32(cr + j, pv);
            } else {
                const float32x4_t cv = vld1q_f32(cr + j);
                vst1q_f32(
                    cr + j,
                    operation > 0 ? vaddq_f32(cv, pv) : vsubq_f32(cv, pv));
            }
        }
#endif
        for (; j < cols; ++j) {
            if (operation == 0) {
                cr[j] = pr[j];
            } else if (operation > 0) {
                cr[j] += pr[j];
            } else {
                cr[j] -= pr[j];
            }
        }
    }
}

#if defined(__linux__) && defined(COB_USE_PORTABLE_STRASSEN)
#include "cob_cblas_leaf.inc"
#endif

/* Explicit crossover or external-leaf configurations keep their selected schedule. */
#if defined(COB_USE_NATIVE_PANELS) && COB_ENABLE_RECTANGULAR_STRASSEN && \
    defined(COB_PORTABLE_STRASSEN_MIN_DIM_DEFAULTED) && !defined(COB_RECTANGULAR_MIN_HARMONIC_DIM) && \
    !defined(COB_USE_CBLAS_LEAF)
#define COB_USE_FUSED_STRASSEN 1
#include "cob_fused_strassen.inc"
#endif

#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME)
extern int cob_sgemm_sme_fused_tiles(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc);
extern int cob_sgemm_strassen_sme_leaf(int m, int n, int k,
    const float* a, int lda, const float* b, int ldb, float* c, int ldc);
#endif

#if defined(COB_USE_PORTABLE_STRASSEN)
static int cob_strassen_leaf(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    /* Bypass the public dispatcher. The ordinary one-shot native kernel
       owns its packing, including the existing allocation fallback. */
#if defined(COB_USE_CBLAS_LEAF)
    if (cob_cblas_leaf_is_serial()) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k,
            1.0f, a, lda, b, ldb, 0.0f, c, ldc);
        return 1;
    }
#endif
    cob_sgemm_rowmajor_fallback(m, n, k, a, lda, b, ldb, c, ldc);
    return 1;
}
#endif

#if COB_ENABLE_RECTANGULAR_STRASSEN && \
    (defined(COB_USE_PORTABLE_STRASSEN) || \
     (defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME)))
#define COB_USE_RECTANGULAR_STRASSEN 1
#ifndef COB_RECTANGULAR_MIN_HARMONIC_DIM
#if defined(COB_USE_PORTABLE_STRASSEN)
#define COB_RECTANGULAR_MIN_HARMONIC_DIM 1536
#else
#define COB_RECTANGULAR_MIN_HARMONIC_DIM 3072
#endif
#endif
#if COB_RECTANGULAR_MIN_HARMONIC_DIM < 128
#error "COB_RECTANGULAR_MIN_HARMONIC_DIM must be at least 128"
#endif

/* Strassen saves work proportional to M*N*K and forms temporaries of size
   M*N + M*K + N*K. Their ratio scales with the harmonic dimension. */
static int cob_strassen_rectangle_is_eligible(int m, int n, int k)
{
    const int smallest = cob_min_i32(m, cob_min_i32(n, k));
    const int largest = m > n ? (m > k ? m : k) : (n > k ? n : k);
    if (smallest < COB_RECTANGULAR_MIN_HARMONIC_DIM / 2 ||
        (int64_t)largest > 8 * (int64_t)smallest || n < 128) return 0;

    const double areas = (double)m*n + (double)m*k + (double)n*k;
    /* Three half-product buffers in FP32 consume one byte per element of
       the three full matrix areas. Bound the newly enabled temporary. */
    return areas <= 256.0 * 1024 * 1024 &&
           3.0 * m * n * k >= COB_RECTANGULAR_MIN_HARMONIC_DIM * areas;
}

static void cob_strassen_complete_edges(int m, int n, int k,
    int core_m, int core_n, int core_k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (k != core_k) {
        const float* last_b = b + (size_t)core_k * ldb;
        for (int i = 0; i < core_m; ++i) {
            const float last_a = a[(size_t)i * lda + core_k];
            float* row = c + (size_t)i * ldc;
            for (int j = 0; j < core_n; ++j) row[j] += last_a * last_b[j];
        }
    }
    /* Both edges use the complete K. Their narrow dimensions preclude
       redispatch to this seven-product decomposition. */
    if (n != core_n) {
        cob_sgemm_rowmajor_base(core_m, n - core_n, k, a, lda, b + core_n, ldb,
            c + core_n, ldc);
    }
    if (m != core_m) {
        cob_sgemm_rowmajor_base(1, n, k, a + (size_t)core_m * lda, lda, b, ldb,
            c + (size_t)core_m * ldc, ldc);
    }
}
#endif

#if COB_ENABLE_RECURSIVE_STRASSEN && defined(COB_USE_PORTABLE_STRASSEN) && defined(__linux__)
#define COB_USE_RECURSIVE_STRASSEN 1
#ifndef COB_RECURSIVE_MIN_DIM
#define COB_RECURSIVE_MIN_DIM 3072
#endif
#ifndef COB_RECURSIVE_MAX_DIM
#define COB_RECURSIVE_MAX_DIM 5120
#endif
#if COB_RECURSIVE_MIN_DIM < 128 || COB_RECURSIVE_MAX_DIM < COB_RECURSIVE_MIN_DIM
#error "Invalid recursive Strassen dimension bounds"
#endif

static int cob_recursive_square_is_eligible(int m, int n, int k)
{
    return m == n && n == k && m % 128 == 0 &&
           m >= COB_RECURSIVE_MIN_DIM && m <= COB_RECURSIVE_MAX_DIM;
}

typedef int (*cob_product_fn)(int, int, int, const float*, int,
    const float*, int, float*, int);

/* Winograd's seven-product identity uses eight operand additions and
   seven output additions. Reuse S1/T1 as S2/T2 and then as S4/T4.
   The outer Strassen level owns these three quarter-matrix temporaries. */
static int cob_winograd_product(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, float* scratch, float* child_scratch,
    cob_product_fn leaf)
{
    if (!scratch) return leaf(m, n, k, a, lda, b, ldb, c, ldc);
    const int mr = m / 2, nc = n / 2, kr = k / 2;
    const float* a11 = a;
    const float* a12 = a + kr;
    const float* a21 = a + (size_t)mr * lda;
    const float* a22 = a21 + kr;
    const float* b11 = b;
    const float* b12 = b + nc;
    const float* b21 = b + (size_t)kr * ldb;
    const float* b22 = b21 + nc;
    float* c11 = c;
    float* c12 = c + nc;
    float* c21 = c + (size_t)mr * ldc;
    float* c22 = c21 + nc;
    float* s = scratch;
    float* t = s + (size_t)mr * kr;
    float* p = t + (size_t)kr * nc;

    /* A second level uses the same schedule and reuses one child workspace. */
#if defined(COB_USE_CBLAS_LEAF) && defined(COB_USE_RECTANGULAR_STRASSEN)
#define COB_WINOGRAD_LEAF(...) (child_scratch ? \
    cob_winograd_product(__VA_ARGS__, child_scratch, NULL, leaf) : leaf(__VA_ARGS__))
#else
    (void)child_scratch;
#define COB_WINOGRAD_LEAF leaf
#endif

    /* P1 and P2 go to C quadrants directly. */
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, a11, lda, b11, ldb, c21, ldc) ||
        !COB_WINOGRAD_LEAF(mr, nc, kr, a12, lda, b21, ldb, c11, ldc)) return 0;
    cob_strassen_linear2(s, mr, kr, a21, lda, a22, lda, 1);
    cob_strassen_linear2(t, kr, nc, b12, ldb, b11, ldb, -1);
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, s, kr, t, nc, c22, ldc)) return 0;
    cob_strassen_linear2(s, mr, kr, s, kr, a11, lda, -1);
    cob_strassen_linear2(t, kr, nc, b22, ldb, t, nc, -1);
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, s, kr, t, nc, c12, ldc)) return 0;

    /* C contains P2, P6, P1, P5. Share U2=P1+P6 and U4=U2+P5. */
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nc; ++j) {
            const size_t z = (size_t)i * ldc + j;
            const float p1 = c21[z];
            const float u2 = p1 + c12[z];
            const float u4 = u2 + c22[z];
            c11[z] += p1;
            c12[z] = u4;
            c21[z] = u2;
            c22[z] = u4;
        }
    }
    cob_strassen_linear2(s, mr, kr, a12, lda, s, kr, -1);
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, s, kr, b22, ldb, p, nc)) return 0;
    cob_strassen_merge_product(c12, ldc, p, mr, nc, 1);
    cob_strassen_linear2(t, kr, nc, t, nc, b21, ldb, -1);
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, a22, lda, t, nc, p, nc)) return 0;
    cob_strassen_merge_product(c21, ldc, p, mr, nc, -1);
    cob_strassen_linear2(s, mr, kr, a11, lda, a21, lda, -1);
    cob_strassen_linear2(t, kr, nc, b22, ldb, b12, ldb, -1);
    if (!COB_WINOGRAD_LEAF(mr, nc, kr, s, kr, t, nc, p, nc)) return 0;
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nc; ++j) {
            const float p7 = p[(size_t)i * nc + j];
            const size_t z = (size_t)i * ldc + j;
            c21[z] += p7;
            c22[z] += p7;
        }
    }
#undef COB_WINOGRAD_LEAF
    return 1;
}
#if defined(COB_USE_CBLAS_LEAF) && defined(COB_USE_RECTANGULAR_STRASSEN)
#include "cob_openblas_winograd.inc"
#endif

#endif

static int cob_sgemm_rowmajor_strassen1(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    const int min_dim = cob_min_i32(cob_min_i32(m, n), k);
    const int max_dim = m > n ? (m > k ? m : k) : (n > k ? n : k);
    const int legacy_geometry = 3 * (int64_t)max_dim <= 4 * (int64_t)min_dim &&
        lda == k && ldb == n && m % 64 == 0 && n % 64 == 0 && k % 64 == 0;
#if defined(COB_USE_RECTANGULAR_STRASSEN)
    const int full_m = m, full_n = n, full_k = k;
#endif
    if (legacy_geometry) {
#if defined(COB_USE_PORTABLE_STRASSEN)
        if (min_dim < COB_PORTABLE_STRASSEN_MIN_DIM) return 0;
        const size_t c_span = (size_t)(m - 1) * ldc + n;
        if (cob_f32_ranges_overlap(c, c_span, a, (size_t)m * k) ||
            cob_f32_ranges_overlap(c, c_span, b, (size_t)k * n)) return 0;
#else
        const int lower_square = m == n && n == k &&
            min_dim >= COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM;
        if (!lower_square && min_dim < COB_SGEMM_STRASSEN1_MIN_DIM) return 0;
#endif
    } else {
#if defined(COB_USE_RECTANGULAR_STRASSEN)
        if (lda < k || ldb < n || ldc < n || !cob_strassen_rectangle_is_eligible(m, n, k)) {
            return 0;
        }
#if defined(COB_USE_APPLE_AMX)
        if (!cob_apple_sme2p1_available()) return 0;
#endif
        const size_t c_span = (size_t)(m - 1) * ldc + n;
        if (cob_f32_ranges_overlap(c, c_span, a, (size_t)(m - 1) * lda + k) ||
            cob_f32_ranges_overlap(c, c_span, b, (size_t)(k - 1) * ldb + n)) return 0;
        m -= m % 2;
        n -= n % 128;
        k -= k % 2;
#else
        return 0;
#endif
    }

    const int mh = m / 2;
    const int nh = n / 2;
    const int kh = k / 2;
#if defined(COB_USE_APPLE_AMX)
    int (*const cob_strassen_leaf)(int, int, int, const float*, int,
        const float*, int, float*, int) =
#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME)
        nh % 64 == 0 && cob_apple_sme2p1_available() ?
            cob_sgemm_strassen_sme_leaf :
#endif
            cob_sgemm_rowmajor_amx;
#endif
    const size_t x_values = (size_t)mh * (size_t)kh;
    const size_t y_values = (size_t)kh * (size_t)nh;
    const size_t p_values = (size_t)mh * (size_t)nh;
    const size_t parent_values = x_values + y_values + p_values;
#if defined(COB_USE_RECURSIVE_STRASSEN)
    size_t child_values = legacy_geometry && cob_recursive_square_is_eligible(m, n, k)
        ? parent_values / 4 : 0;
    float* workspace = cob_aligned_alloc(128, (parent_values + child_values) * sizeof(float));
    if (workspace == NULL && child_values != 0) {
        child_values = 0;
        workspace = cob_aligned_alloc(128, parent_values * sizeof(float));
    }
    float* child = workspace && child_values ? workspace + parent_values : NULL;
#define COB_STRASSEN_CHILD(...) cob_winograd_product(__VA_ARGS__, child, NULL, cob_strassen_leaf)
#else
    float* workspace = cob_aligned_alloc(128, parent_values * sizeof(float));
#define COB_STRASSEN_CHILD cob_strassen_leaf
#endif
    if (workspace == NULL) {
        return 0;
    }
    float* x = workspace;
    float* y = x + x_values;
    float* p = y + y_values;

    const float* a11 = a;
    const float* a12 = a + kh;
    const float* a21 = a + (size_t)mh * (size_t)lda;
    const float* a22 = a21 + kh;
    const float* b11 = b;
    const float* b12 = b + nh;
    const float* b21 = b + (size_t)kh * (size_t)ldb;
    const float* b22 = b21 + nh;
    float* c11 = c;
    float* c12 = c + nh;
    float* c21 = c + (size_t)mh * (size_t)ldc;
    float* c22 = c21 + nh;

    /* The outer level forms seven products using three half-matrix buffers.
       M2, M3 and M4 initially occupy their destination quadrants. Recombine
       the other products in the existing per-quadrant evaluation order. */
    cob_strassen_linear2(x, mh, kh, a21, lda, a22, lda, 1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, x, kh, b11, ldb, c21, ldc)) {
        free(workspace);
        return 0;
    }

    cob_strassen_linear2(y, kh, nh, b12, ldb, b22, ldb, -1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, a11, lda, y, nh, c12, ldc)) {
        free(workspace);
        return 0;
    }

    cob_strassen_linear2(y, kh, nh, b21, ldb, b11, ldb, -1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, a22, lda, y, nh, c11, ldc)) {
        free(workspace);
        return 0;
    }

    cob_strassen_linear2(x, mh, kh, a11, lda, a22, lda, 1);
    cob_strassen_linear2(y, kh, nh, b11, ldb, b22, ldb, 1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, x, kh, y, nh, p, nh)) {
        free(workspace);
        return 0;
    }
    cob_strassen_merge_m1(c11, c12, c21, c22, ldc, p, mh, nh);

    cob_strassen_linear2(x, mh, kh, a11, lda, a12, lda, 1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, x, kh, b22, ldb, p, nh)) {
        free(workspace);
        return 0;
    }
    cob_strassen_merge_m5(c11, c12, ldc, p, mh, nh);

    cob_strassen_linear2(x, mh, kh, a21, lda, a11, lda, -1);
    cob_strassen_linear2(y, kh, nh, b11, ldb, b12, ldb, 1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, x, kh, y, nh, p, nh)) {
        free(workspace);
        return 0;
    }
    cob_strassen_merge_product(c22, ldc, p, mh, nh, 1);

    cob_strassen_linear2(x, mh, kh, a12, lda, a22, lda, -1);
    cob_strassen_linear2(y, kh, nh, b21, ldb, b22, ldb, 1);
    if (!COB_STRASSEN_CHILD(mh, nh, kh, x, kh, y, nh, p, nh)) {
        free(workspace);
        return 0;
    }
    cob_strassen_merge_product(c11, ldc, p, mh, nh, 1);

#undef COB_STRASSEN_CHILD
    free(workspace);
#if defined(COB_USE_RECTANGULAR_STRASSEN)
    if (!legacy_geometry) {
        cob_strassen_complete_edges(full_m, full_n, full_k, m, n, k, a, lda, b, ldb, c, ldc);
    }
#endif
    return 1;
}

#endif

#if defined(COB_USE_APPLE_AMX)
/* Compact aligned matrices let the existing block kernels reuse panels even
   when the original rows or output tiles end on an odd boundary. */
static void cob_copy_padded_rows(
    float* dst, int padded_rows, int padded_cols,
    const float* src, int rows, int cols, int ld)
{
    for (int i = 0; i < rows; ++i) {
        float* row = dst + (size_t)i * (size_t)padded_cols;
        memcpy(row, src + (size_t)i * (size_t)ld, (size_t)cols * sizeof(float));
        memset(row + cols, 0, (size_t)(padded_cols - cols) * sizeof(float));
    }
    memset(dst + (size_t)rows * (size_t)padded_cols, 0,
        (size_t)(padded_rows - rows) * (size_t)padded_cols * sizeof(float));
}

static int cob_sgemm_rowmajor_padded(
    int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if ((m % 32 == 0 && n % 32 == 0) || m < 2048 || n < 2048 || k < 2048 ||
        m > 8192 || n > 8192 || k > 8192) {
        return 0;
    }
    const int smallest = cob_min_i32(cob_min_i32(m, n), k);
    const int largest = m > n ? (m > k ? m : k) : (n > k ? n : k);
    if (3 * largest > 4 * smallest) {
        return 0;
    }

    const int mp = (m + 63) / 64 * 64;
    const int np = (n + 63) / 64 * 64;
    const int kp = (k + 63) / 64 * 64;
    const int copy_a = m != mp || k != kp || lda != kp;
    const int copy_b = k != kp || n != np || ldb != np;
    const size_t a_count = copy_a ? (size_t)mp * (size_t)kp : 0;
    const size_t b_count = copy_b ? (size_t)kp * (size_t)np : 0;
    const size_t c_count = (size_t)mp * (size_t)np;
    float* workspace = cob_aligned_alloc(128, (a_count + b_count + c_count) * sizeof(float));
    if (workspace == NULL) {
        return 0;
    }
    float* bp = workspace + a_count;
    float* cp = bp + b_count;
    if (copy_a) {
        cob_copy_padded_rows(workspace, mp, kp, a, m, k, lda);
        a = workspace;
    }
    if (copy_b) {
        cob_copy_padded_rows(bp, kp, np, b, k, n, ldb);
        b = bp;
    }
    /* All padded dimensions are multiples of 64, so this dispatches once
       to the normal aligned kernel or its existing allocation fallback. */
    cob_sgemm_rowmajor_base(mp, np, kp, a, kp, b, np, cp, np);
    for (int i = 0; i < m; ++i) {
        memcpy(c + (size_t)i * (size_t)ldc, cp + (size_t)i * (size_t)np,
            (size_t)n * sizeof(float));
    }
    free(workspace);
    return 1;
}
#endif

#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
extern int cob_sme_vector_strip(size_t m, size_t n, size_t k, const float *a, size_t lda,
                                const float *b, size_t ldb, float *c, size_t ldc, size_t depth);
extern int cob_sme_few_wide(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                            float *c, int ldc, int depth);
extern int cob_sgemm_sme_few_rows(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc);
#elif defined(COB_USE_SKINNY_GEMM)
/* For a handful of output rows each B value has little reuse. Stream B in
   short K strips directly; all accumulators keep increasing K order. */
#if defined(COB_USE_X86_SIMD)
#define COB_THIN_TARGET __attribute__((target("avx2,fma")))
typedef __m256 cob_thin_vector;
enum { COB_THIN_LANES = 8 };
#define COB_THIN_LOAD(p) _mm256_loadu_ps(p)
#define COB_THIN_STORE(p, v) _mm256_storeu_ps((p), (v))
#define COB_THIN_ZERO() _mm256_setzero_ps()
#define COB_THIN_FMA(c, b, a) _mm256_fmadd_ps(_mm256_set1_ps(a), (b), (c))
#else
#define COB_THIN_TARGET
typedef float32x4_t cob_thin_vector;
enum { COB_THIN_LANES = 4 };
#define COB_THIN_LOAD(p) vld1q_f32(p)
#define COB_THIN_STORE(p, v) vst1q_f32((p), (v))
#define COB_THIN_ZERO() vdupq_n_f32(0)
#define COB_THIN_FMA(c, b, a) vfmaq_n_f32((c), (b), (a))
#endif
enum { COB_THIN_COLS = 16, COB_THIN_VECTORS = COB_THIN_COLS / COB_THIN_LANES };

COB_THIN_TARGET __attribute__((always_inline)) static inline void cob_thin_tile(
    int rows, int k, const float* a, int lda, const float* b, int ldb,
    float* c, int ldc, int first)
{
    cob_thin_vector accum[4][COB_THIN_VECTORS];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < COB_THIN_VECTORS; ++j) {
            accum[i][j] = first ? COB_THIN_ZERO() :
                COB_THIN_LOAD(c + (size_t)i * ldc + j * COB_THIN_LANES);
        }
    }
    for (int p = 0; p < k; ++p) {
        const float* bp = b + (size_t)p * ldb;
        cob_thin_vector bv[COB_THIN_VECTORS];
        for (int j = 0; j < COB_THIN_VECTORS; ++j) {
            bv[j] = COB_THIN_LOAD(bp + j * COB_THIN_LANES);
        }
        for (int i = 0; i < rows; ++i) {
            const float av = a[(size_t)i * lda + p];
            for (int j = 0; j < COB_THIN_VECTORS; ++j) {
                accum[i][j] = COB_THIN_FMA(accum[i][j], bv[j], av);
            }
        }
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < COB_THIN_VECTORS; ++j) {
            COB_THIN_STORE(c + (size_t)i * ldc + j * COB_THIN_LANES, accum[i][j]);
        }
    }
}

COB_THIN_TARGET static void cob_sgemm_few_rows(int m, int n, int k,
    const float* a, int lda, const float* b, int ldb, float* c, int ldc)
{
    const int full_cols = n / COB_THIN_COLS * COB_THIN_COLS;
    for (int p = 0; p < k;) {
        const int kb = cob_min_i32(16, k - p);
        for (int j = 0; j < full_cols; j += COB_THIN_COLS) {
            const float* bp = b + (size_t)p * ldb + j;
            for (int i = 0; i < m;) {
                const float* ap = a + (size_t)i * lda + p;
                float* cp = c + (size_t)i * ldc + j;
                const int remain = m - i;
                /* Split five as three plus two to avoid a single-row tail. */
                if (remain == 2) {
                    cob_thin_tile(2, kb, ap, lda, bp, ldb, cp, ldc, p == 0);
                    i += 2;
                } else if (remain == 3 || remain == 5) {
                    cob_thin_tile(3, kb, ap, lda, bp, ldb, cp, ldc, p == 0);
                    i += 3;
                } else {
                    cob_thin_tile(4, kb, ap, lda, bp, ldb, cp, ldc, p == 0);
                    i += 4;
                }
            }
        }
        p += kb;
    }
    /* B's final row need not have accessible storage after its last column. */
    for (int i = 0; i < m; ++i) {
        for (int j = full_cols; j < n; ++j) {
            float sum = 0;
            for (int p = 0; p < k; ++p) {
                sum = __builtin_fmaf(a[(size_t)i * lda + p], b[(size_t)p * ldb + j], sum);
            }
            c[(size_t)i * ldc + j] = sum;
        }
    }
}
#undef COB_THIN_TARGET
#undef COB_THIN_LOAD
#undef COB_THIN_STORE
#undef COB_THIN_ZERO
#undef COB_THIN_FMA
#endif

#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
extern int cob_sgemm_sme_one_column(int m, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc);
#endif

#if defined(COB_USE_HK15) || (defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX))
#include "cob_dot_pattern.inc"
#endif

#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
#include "cob_sme_plan.h"

extern int cob_sgemm_sme_classical(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, int max_depth);

extern int cob_sgemm_sme_wide(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, int slab);

extern int cob_sgemm_sme_fixed(int m, int n, int k, const float *a, int lda, const float *b,
                               int ldb, float *c, int ldc, int group, float step_a, float step_b);
extern int cob_sme_peak_below(const float *out, size_t rows, size_t width, size_t stride,
                              float bound);
extern int cob_sme_long_column(size_t m, size_t k, const float *a, size_t lda, const float *b,
                               float *c, size_t depth);
extern int cob_sme_few_columns(int m, int n, int k, const float *a, int lda, const float *b,
                               float *c, int max_depth);

#include "cob_sme_accuracy.inc"
#include "cob_neon_tiny.inc"
#include "cob_neon_deep.inc"

static int cob_sme_compact_candidate(int m, int n, int k)
{
    return m >= 2 && m <= 256 && n >= 2 && n <= 512 && k >= 9 && k <= 128 &&
        ((m <= 48 && n <= 48 && k <= 48) ||
         (((m | n | k) & 15) == 0 && (n <= 32 || n % 64 == 16 || k <= 32)));
}

#if COB_SGEMM_STRASSEN1
/* Avoid padding a large ragged output when a classical tile can
   store its live rows and columns directly. */
static int cob_sme_ragged_output(int m, int n, int k)
{
    return ((m | n) & 31) && m >= 1536 && n >= 1536 && k >= 1536;
}

/* Let the streaming kernel choose one or two levels. It accepts
   independent strides and can finish a partial row or column panel. */
static int cob_sme_fused_shape(int m, int n, int k, int lda, int ldb)
{
    (void)lda;
    (void)ldb;
    const int square = m == n && n == k;
#if defined(COB_SGEMM_STRASSEN1_MIN_DIM_DEFAULTED) && defined(COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM_DEFAULTED)
    const int square_min = 2560;
#else
    const int square_min = COB_SGEMM_STRASSEN1_SQUARE_MIN_DIM;
#endif
#if defined(COB_USE_RECTANGULAR_STRASSEN)
    if (square) {
        if (n < square_min) return 0;
    } else {
#if !defined(COB_SGEMM_STRASSEN1_MIN_DIM_DEFAULTED)
        /* Keep an explicit crossover for the compact balanced products
           governed by the legacy Strassen dispatcher. */
        const int small = cob_min_i32(m, cob_min_i32(n, k));
        const int large = m > n ? (m > k ? m : k) : (n > k ? n : k);
        if (small < COB_SGEMM_STRASSEN1_MIN_DIM && 3*(int64_t)large <= 4*(int64_t)small &&
            lda == k && ldb == n && ((m | n | k) & 63) == 0) return 0;
#endif
        if (!cob_strassen_rectangle_is_eligible(m, n, k)) return 0;
    }
#else
    if (!square || n < square_min || n % 128 != 0) return 0;
#endif
    return m <= 16384 && n <= 16384 && k <= 32768;
}

static int cob_sme_try_fused(int m, int n, int k, const float *a, int lda,
    const float *b, int ldb, float *c, int ldc)
{
    if (!cob_sme_fused_shape(m, n, k, lda, ldb) || !a || !b || !c ||
        lda < k || ldb < n || ldc < n || !cob_apple_sme2p1_available()) return 0;
    const size_t span = (size_t)(m - 1) * ldc + n;
    if (cob_f32_ranges_overlap(c, span, a, (size_t)(m - 1) * lda + k) ||
        cob_f32_ranges_overlap(c, span, b, (size_t)(k - 1) * ldb + n)) return 0;
    const int rows = m - m % 2, cols = n - n % 2, depth = k - k % 2;
    if (!cob_sgemm_sme_fused_tiles(rows, cols, depth, a, lda, b, ldb, c, ldc)) return 0;
#if defined(COB_USE_RECTANGULAR_STRASSEN)
    cob_strassen_complete_edges(m, n, k, rows, cols, depth, a, lda, b, ldb, c, ldc);
#endif
    return 1;
}
#endif

static int cob_sgemm_try_sme_classical(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (m < 17 || n < 2 || k < 1 || !cob_apple_sme2p1_available()) return 0;
    const size_t c_span = (size_t)(m - 1) * ldc + n;
    if (cob_f32_ranges_overlap(c, c_span, a, (size_t)(m - 1) * lda + k) ||
        cob_f32_ranges_overlap(c, c_span, b, (size_t)(k - 1) * ldb + n)) return 0;
    return cob_sgemm_sme_classical(m, n, k, a, lda, b, ldb, c, ldc, 2048);
}
#endif

#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
#if defined(COB_ENABLE_APPLE_MEDIUM_WIDE) && COB_ENABLE_APPLE_MEDIUM_WIDE
extern int cob_sgemm_sme_medium_wide(int m, int n, int k, const float *a, int lda,
    const float *b, int ldb, float *c, int ldc);
#endif
extern int cob_sgemm_sme_tiny(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc);
#endif

#if defined(COB_ENABLE_N2_SMALL) && COB_ENABLE_N2_SMALL && defined(__linux__) && \
    defined(__aarch64__) && defined(COB_USE_NEON) && defined(__ARM_NEON)
#define COB_USE_N2_SMALL 1
#include "cob_n2_small.inc"
#endif

#if defined(COB_WITH_STRASSEN_SME_LEAF)
/* bench_gemm uses compact strides and 128-byte aligned storage. */
__attribute__((visibility("hidden")))
int cob_apple_reuse_hint(int m, int n, int k, int both)
{
#if defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
    return cob_reuse_candidate(m, n, k, n, 0, both);
#else
    (void)m; (void)n; (void)k; (void)both;
    return 0;
#endif
}

/* For bench_gemm only. Predict the preferred path for its compact,
   disjoint inputs using the same selectors as the product. Allocation
   failures can still send the call to a fallback. No tracing or counters
   on the timed path. */
__attribute__((visibility("hidden")))
const char *cob_apple_one_shot_hint(int m, int n, int k, const float *a, const float *b)
{
#if defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
    if (!cob_apple_sme2p1_available()) return NULL;
#if defined(COB_USE_HK15)
    return "hk15_dispatch";
#endif
    if (cob_sme_check_shape(m, n, k, n, n)) {
        if (cob_sme_column_group(n, k, b, n, n)) return "sme_long_column";
        const int depth = cob_sme_narrow_depth(m, n, k, b, n, n);
        if (cob_neon_deep_shape(m, n, k, n, n, depth)) return "neon_deep_dots";
        if (depth) return "sme_column_dots";
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
        if (cob_sme_row_depth(m, n, k, a, k)) return "sme_row_slabs";
#endif
        const enum cob_dot_pattern pattern = cob_sme_input_pattern(m, n, k, a, k, b, n, 0);
        cob_sme_fixed_format fmt;
        if (cob_sme_fixed_candidate(m, n, k, a, k, b, n, pattern, &fmt))
            return fmt.group == 4 ? "sme_int8_candidate" : "sme_int16_candidate";
        if (pattern == COB_DOTS_PARALLEL && cob_sme_maybe_gram(m, n, k, a, k, b, n))
            return "sme_gram_candidate";
        if (pattern == COB_DOTS_LINES) return "sme_line_candidate";
        if (pattern == COB_DOTS_PARALLEL) return "sme_wide_guard";
        if (pattern == COB_DOTS_SPARSE) return "sme_sparse_guard";
        if (pattern == COB_DOTS_COHERENT && (k > 512 || m <= 16 || n == 1))
            return "sme_short_reductions";
    }
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
    if (n == 1 && k >= 64) return "sme_one_column";
#endif
    if (cob_neon_tiny_shape(m, n, k)) return "neon_tiny";
    if (n == 1) return "matrix_vector";
#if defined(COB_ENABLE_APPLE_MEDIUM_WIDE) && COB_ENABLE_APPLE_MEDIUM_WIDE
    if (m >= 24 && m <= 55 && n >= 1024 && n <= 4096 && k >= 96 && k <= 384)
        return "sme_medium_wide";
#endif
    if (cob_sme_compact_candidate(m, n, k)) {
        switch (cob_sme_compact_plan(m, n, k)) {
        case COB_COMPACT_EDGE: return "sme_edge";
        case COB_COMPACT_RECT: return "sme_compact";
        case COB_COMPACT_SMALL: return "sme_small";
        case COB_COMPACT_NONE: break;
        }
    }
    if (cob_sme_column_dots(m, n, k, n, n)) return "sme_column_dots";
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
    if (m <= COB_SKINNY_GEMM_MAX_ROWS)
        return cob_sme_strip_depth(m, n, k, a, k) ? "sme_vector_strip" : "sme_few_rows";
#endif
#if COB_SGEMM_STRASSEN1
    if (!cob_sme_ragged_output(m, n, k) && cob_sme_fused_shape(m, n, k, k, n))
        return cob_sme_two_levels(m - m % 2, n - n % 2, k - k % 2) ? "sme_strassen2" : "sme_strassen1";
#endif
    switch (cob_sme_classical_plan(m, n, k, n, 2048)) {
    case COB_SME_RESIDENT: return "sme_resident_b";
    case COB_SME_NARROW: return "sme_narrow";
    case COB_SME_DIRECT: return "sme_direct_rows";
    case COB_SME_COLUMNS: return "sme_stream_columns";
    case COB_SME_ROWS: return "sme_stream_rows";
    case COB_SME_PACKED: return "sme_packed";
    }
#else
    (void)m; (void)n; (void)k; (void)a; (void)b;
#endif
    return NULL;
}
#endif

/* Shared unguarded dispatch. The public entry point checks susceptible
   Apple products once, including all of their output tiles. */
static void cob_sgemm_ordinary(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
#ifdef COB_USE_X86_STREAM_B
    if (cob_try_stream_b(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
#if defined(COB_USE_CBLAS_LEAF) && defined(COB_USE_RECTANGULAR_STRASSEN) && defined(COB_USE_RECURSIVE_STRASSEN)
    if (cob_cblas_winograd_try(m, n, k, a, lda, b, ldb, c, ldc, 2048)) return;
#endif
#ifdef COB_USE_N2_SMALL
    if (cob_n2_try_sgemm(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
#if defined(COB_ENABLE_APPLE_MEDIUM_WIDE) && COB_ENABLE_APPLE_MEDIUM_WIDE
    if (m >= 24 && m <= 55 && n >= 1024 && n <= 4096 && k >= 96 && k <= 384 &&
        a && b && c && lda >= k && ldb >= n && ldc >= n && cob_apple_sme2p1_available() &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, b, (size_t)(k - 1) * ldb + n) &&
        cob_sgemm_sme_medium_wide(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
    if (cob_neon_tiny_shape(m, n, k) && a && b && c && lda >= k && ldb >= n && ldc >= n &&
        cob_apple_sme2p1_available() &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, b, (size_t)(k - 1) * ldb + n)) {
        cob_neon_tiny(m, n, k, a, lda, b, ldb, c, ldc);
        return;
    }
    if (cob_sme_compact_candidate(m, n, k) &&
        a && b && c && lda >= k && ldb >= n && ldc >= n && cob_apple_sme2p1_available() &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, b, (size_t)(k - 1) * ldb + n) &&
        cob_sgemm_sme_tiny(m, n, k, a, lda, b, ldb, c, ldc)) {
        return;
    }
#endif
#if defined(COB_USE_NATIVE_PANELS)
    if (cob_try_panel_few_rows(m, n, k, a, lda, b, ldb, c, ldc)) return;
#if defined(COB_USE_SMALL_X86)
    if (cob_try_small_x86(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
    if (cob_try_short_axes(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
#if defined(COB_USE_APPLE_AMX) && defined(COB_USE_APPLE_SME) && defined(COB_WITH_STRASSEN_SME_LEAF) && COB_SGEMM_STRASSEN1
    if (cob_sme_ragged_output(m, n, k) &&
        a && b && c && lda >= k && ldb >= n && ldc >= n &&
        cob_sgemm_try_sme_classical(m, n, k, a, lda, b, ldb, c, ldc)) return;
    if (cob_sme_try_fused(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
    if (n == 1 && m >= 1 && k >= 64 && a && b && c && lda >= k && ldb > 0 && ldc > 0 &&
        cob_apple_sme2p1_available() &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + 1, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + 1, b, (size_t)(k - 1) * ldb + 1) &&
        cob_sgemm_sme_one_column(m, k, a, lda, b, ldb, c, ldc)) {
        return;
    }
#endif
#if defined(COB_USE_SKINNY_GEMM)
    if (m >= COB_SKINNY_MIN_ROWS && m <= COB_SKINNY_GEMM_MAX_ROWS &&
#if defined(COB_USE_SME_FEW_ROWS)
        n >= 2 && k >= 1 &&
#else
        n >= 256 && k >= 64 &&
#endif
        a && b && c && lda >= k && ldb >= n && ldc >= n &&
#if defined(COB_USE_X86_SIMD)
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        /* Let a complete row tile use the ordinary packed SIMD kernel. */
#if !defined(COB_DISABLE_X86_AVX512)
        (m < 6 || (m < 8 && __builtin_cpu_supports("avx512f"))) &&
#else
        m < 6 &&
#endif
#elif defined(COB_USE_APPLE_AMX) && defined(COB_USE_APPLE_SME)
        cob_apple_sme2p1_available() &&
#endif
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, a, (size_t)(m - 1) * lda + k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m - 1) * ldc + n, b, (size_t)(k - 1) * ldb + n)) {
#if defined(COB_USE_SME_FEW_ROWS)
        const int strip = cob_sme_strip_depth(m, n, k, a, lda);
        if (strip && cob_sme_vector_strip(m, n, k, a, lda, b, ldb, c, ldc, strip)) return;
        if (cob_sgemm_sme_few_rows(m, n, k, a, lda, b, ldb, c, ldc)) {
            return;
        }
#else
        cob_sgemm_few_rows(m, n, k, a, lda, b, ldb, c, ldc);
        return;
#endif
    }
#endif

#if defined(COB_USE_APPLE_AMX)
    if (m > 0 && n > 0 && k > 0 && a != NULL && b != NULL && c != NULL &&
        lda >= k && ldb >= n && ldc >= n &&
        (cob_sgemm_rowmajor_padded(m, n, k, a, lda, b, ldb, c, ldc) ||
#if COB_SGEMM_STRASSEN1
        cob_sgemm_rowmajor_strassen1(m, n, k, a, lda, b, ldb, c, ldc) ||
#endif
#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME)
        cob_sgemm_try_sme_classical(m, n, k, a, lda, b, ldb, c, ldc) ||
#endif
        cob_sgemm_rowmajor_amx(m, n, k, a, lda, b, ldb, c, ldc)
        )) {
        return;
    }
#endif

#if defined(COB_USE_NEON) && !defined(COB_USE_APPLE_AMX)
    if (m == 1 && n > 0 && k > 0 && a != NULL && b != NULL && c != NULL &&
        lda >= k && ldb >= n && ldc >= n &&
        !cob_f32_ranges_overlap(c, (size_t)n, a, (size_t)k) &&
        !cob_f32_ranges_overlap(c, (size_t)n, b, (size_t)(k - 1) * ldb + n)) {
        cob_sgemm_vector_matrix(n, k, a, b, ldb, c);
        return;
    }
#endif

#if defined(COB_USE_FUSED_STRASSEN)
    if (
#if defined(COB_USE_RECURSIVE_STRASSEN)
        !(lda == k && ldb == n && cob_recursive_square_is_eligible(m, n, k)) &&
#endif
        cob_sgemm_strassen_fused(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif

#if COB_SGEMM_STRASSEN1 && defined(COB_USE_PORTABLE_STRASSEN)
    if (m > 0 && n > 0 && k > 0 && a != NULL && b != NULL && c != NULL && ldc >= n &&
        cob_sgemm_rowmajor_strassen1(m, n, k, a, lda, b, ldb, c, ldc)) {
        return;
    }
#endif

#if defined(COB_USE_SCOPED_X86_MEDIUM)
    if (m >= 64 && m <= 256 && n >= 128 && n <= 4096 && k >= 128 && k <= 1024 &&
        n >= m && (2 * n >= 3 * m || 2 * k >= 3 * m) &&
        !(m <= 128 && n == 128 && k == 128) &&
        a && b && c && lda >= k && ldb >= n && ldc >= n &&
        cob_sgemm_x86_medium_panel(m, n, k, a, lda, b, ldb, c, ldc)) return;
#endif

    cob_sgemm_rowmajor_fallback(m, n, k, a, lda, b, ldb, c, ldc);
}

#ifdef COB_USE_HK15
static
#endif
void cob_sgemm_rowmajor_base(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
#if defined(COB_WITH_STRASSEN_SME_LEAF) && defined(COB_USE_APPLE_SME) && defined(COB_USE_APPLE_AMX)
    if (cob_sme_check_shape(m, n, k, ldb, ldc) && m >= 1 && n >= 1 && a && b && c &&
        lda >= k && ldb >= n && ldc >= n && cob_apple_sme2p1_available() &&
        !cob_f32_ranges_overlap(c, (size_t)(m-1)*ldc+n, a, (size_t)(m-1)*lda+k) &&
        !cob_f32_ranges_overlap(c, (size_t)(m-1)*ldc+n, b, (size_t)(k-1)*ldb+n)) {
        const int group = cob_sme_column_group(n, k, b, ldb, ldc);
        if (group && cob_sme_long_column(m, k, a, lda, b, c, group)) return;
        const int depth = cob_sme_narrow_depth(m, n, k, b, ldb, ldc);
        if (cob_neon_deep_shape(m, n, k, ldb, ldc, depth)) {
            cob_neon_deep_dots(m, n, k, a, lda, b, c);
            return;
        }
        if (depth) {
            if (!cob_sme_few_columns(m, n, k, a, lda, b, c, depth))
                cob_sme_without_workspace(m, n, k, a, lda, b, ldb, c, ldc);
            return;
        }
#if defined(COB_USE_SKINNY_GEMM) && defined(COB_USE_SME_FEW_ROWS)
        const int slab = cob_sme_row_depth(m, n, k, a, lda);
        if (slab && cob_sme_few_wide(m, n, k, a, lda, b, ldb, c, ldc, slab)) return;
#endif
        /* For medium products the ordinary multiply brings the sign
           and magnitude windows into cache. Keep fixed-point and Gram
           candidates on their original path and finish both checks
           before returning the result. */
        const int defer = k >= 512 && k < 1536 && m >= 128 && n >= 128 && m <= 1536 &&
                          n <= 1536 && !cob_sme_fixed_prefix(a, b) &&
                          !cob_sme_maybe_gram(m, n, k, a, lda, b, ldb);
        enum cob_dot_pattern pattern = cob_sme_input_pattern(m, n, k, a, lda, b, ldb, defer);
        if (pattern == COB_DOTS_PENDING) {
            cob_sgemm_ordinary(m, n, k, a, lda, b, ldb, c, ldc);
            if (!cob_sme_risky_pairs(m, n, k, a, lda, b, ldb, COB_DOTS_MIXED)) return;
            pattern = COB_DOTS_PARALLEL;
        }
        cob_sme_fixed_format fmt;
        if (cob_sme_fixed_candidate(m, n, k, a, lda, b, ldb, pattern, &fmt) &&
            cob_sgemm_sme_fixed(m, n, k, a, lda, b, ldb, c, ldc, fmt.group, fmt.left, fmt.right))
            return;
        if (pattern == COB_DOTS_PARALLEL && cob_sme_maybe_gram(m, n, k, a, lda, b, ldb) &&
            cob_sme_gram_product(m, k, a, lda, b, ldb, c, ldc))
            return;
        if (pattern == COB_DOTS_LINES) {
            if (!cob_sme_treat_lines(m, n, k, a, lda, b, ldb, c, ldc))
                cob_sme_coherent_product(m, n, k, a, lda, b, ldb, c, ldc, COB_DOTS_PARALLEL);
            return;
        }
        if (cob_sme_coherent_product(m, n, k, a, lda, b, ldb, c, ldc, pattern)) return;
        /* On small outputs a single high-magnitude pair can dominate
           the error even at moderate depth. */
        if (k >= COB_SME_RESULT_DEPTH || (k >= 1536 && n > 4 && (size_t)m * n <= 16384)) {
            cob_sgemm_ordinary(m, n, k, a, lda, b, ldb, c, ldc);
            cob_sme_check_large(m, n, k, a, lda, b, ldb, c, ldc);
            return;
        }
    }
#endif
    cob_sgemm_ordinary(m, n, k, a, lda, b, ldb, c, ldc);
}

#ifdef COB_USE_HK15
#if defined(COB_ENABLE_HK15_RAGGED) && COB_ENABLE_HK15_RAGGED
#include "cob_hk15_ragged.h"
#endif
#include "cob_hk15.inc"

void cob_sgemm_rowmajor(int m, int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc)
{
    if (cob_hk15_try(m, n, k, a, lda, b, ldb, c, ldc)) return;
    cob_sgemm_rowmajor_base(m, n, k, a, lda, b, ldb, c, ldc);
}
#endif
