#ifndef COB_SME_PLAN_H
#define COB_SME_PLAN_H

#include <stddef.h>

/* Shared by the streaming leaf and the untimed benchmark probe. */
enum cob_small_plan { COB_COMPACT_NONE, COB_COMPACT_EDGE, COB_COMPACT_RECT, COB_COMPACT_SMALL };

static inline enum cob_small_plan cob_sme_compact_plan(int m, int n, int k)
{
    /* One tile can double as the transpose if at most three output
       tiles are active. This avoids a temporary panel for short dots. */
    if (m <= 48 && k <= 48 && (n <= 16 || (m <= 16 && n <= 48 && (m >= 5 || n <= 32))))
        return COB_COMPACT_EDGE;
    /* Use the same packed A for full 16x64 tiles and the final vertical
       strip. A narrow, naturally aligned input needs no partial tiles. */
    if (((m | n | k) & 15) == 0 && (n % 64 == 16 || (n == 32 && m >= 48) || (k <= 32 && n >= 64)))
        return COB_COMPACT_RECT;
    if (m >= 33 && m < 48 && n >= 17 && n <= 48 && k >= 16 && k <= 48) return COB_COMPACT_EDGE;
    if (m > 16 && m <= 32 && n > 16 && n <= 32 && k >= 16 && k <= 48) return COB_COMPACT_SMALL;
    return COB_COMPACT_NONE;
}

enum cob_sme_plan {
    COB_SME_RESIDENT,
    COB_SME_NARROW,
    COB_SME_DIRECT,
    COB_SME_COLUMNS,
    COB_SME_ROWS,
    COB_SME_PACKED
};

/* Below this threshold the one-column kernel limits each partial
   sum directly. At and above it the caller checks the input first. */
enum { COB_SME_COLUMN_SCAN = 2049, COB_SME_DOT_SCAN = 302 };

/* A group of 16 or 64 partial sums per output. Deinterleaving B
   and writing the result in row order both require compact strides. */
static inline int cob_sme_column_dots(int m, int n, int k, int ldb, int ldc)
{
    return m >= 17 && n >= 2 && n <= 4 && ldb == n && ldc == n &&
           (k >= 192 || (k >= 33 && (m >= 32 || n == 2)));
}

/* A tall product can reuse the same B slab across hundreds of tiles.
   Keep the packed operand within 8 MiB even at the full depth limit. */
static inline int cob_sme_tall_panel(int m, int n, int k)
{
    return m >= 512 && n >= 128 && k > 768 && (n <= 512 || (m >= 1024 && n <= 1024 && k > 2048));
}

/* Reusing B through L2 costs one read per 16 rows. The third tile
   needs a smaller panel to keep its second read in cache. */
static inline int cob_sme_direct_panel(size_t m, size_t n, size_t k)
{
    return m <= 48 && n * k <= (size_t)(m <= 32 ? 3072 : 2048) * 1024;
}

/* Single-panel streaming fits deeper slices when B has moderate
   width. At multiples of 512 columns prefer shorter access patterns
   for compact matrices with long strides. */
static inline int cob_sme_mid_panel(int m, int n, int k)
{
    if (m < 49 || m > 512 || n <= 512 || n > 2304 || k < 768 || k > 3072) return 0;
    if (m < 64 && k <= 1152) return 0;
    return n % 512 || (k <= 1536 && m >= 96);
}

/* The shorter groups keep all row tiles busy even at low heights,
   or when the output ends between full 256-column groups. */
static inline int cob_sme_strip_width(int m, int n, int k)
{
    /* Three row tiles can prepare the next single panel of B in
       three equal steps. On wider products use adjacent panels. */
    if (m >= 33 && m <= 48 && n >= 512 && n <= 2304 && k > 1152) return n <= 1536 ? 64 : 128;
    if (cob_sme_mid_panel(m, n, k)) return 64;
    if (m >= 49 && m <= 224 && n >= 256 && n % 256 && k >= 3072 &&
        (n <= 2048 || (!(n % 64) && n <= 4096)))
        return 64;
    if (m >= 33 && m <= 96 && n > 2304 && n % 512 && k >= 192) return 128;
    return 256;
}

/* Near a multiple of 512 floats, successive rows of B drift
   through cache sets slowly. Pack once when enough full row
   tiles would otherwise reload the same columns. Leave exactly
   aligned inputs on the existing packed-panel paths. */
static inline int cob_sme_near_stride(int m, int n, int k, int ldb)
{
    return m >= 384 && n >= 510 && n <= 2050 && ldb == n && k >= 384 && k <= 768 && n % 512 &&
           (n + 2) % 512 <= 4;
}

static inline enum cob_sme_plan cob_sme_classical_plan(int m, int n, int k, int ldb, int max_depth)
{
    /* On a wide, shallow product, packing a wider stripe once avoids
       both strided cache conflicts and repeated transposes of A. */
    if (m >= 64 && k >= 16 && k <= 192 &&
        (n >= 3072 || (m >= 256 && (n >= 1536 || (n >= 768 && (n % 64 || !(ldb % 512)))) &&
                       (size_t)n * k >= 128 * 1024)))
        return COB_SME_RESIDENT;
    if (m >= 17 && n < 64) return COB_SME_NARROW;
    if (cob_sme_tall_panel(m, n, k)) return COB_SME_RESIDENT;
    /* A shallow, wide B can stay in cache for several short row
       panels, even with strides that are multiples of 512 floats.
       Limit the direct path to 4 MiB of B, or 6 MiB for four tiles. */
    if (m >= 17 && m <= 256 && n > 3 * m && n <= 2048 && n == ldb && !(n % 512) &&
        k > 192 && k <= 768 && (size_t)n * k <= (size_t)(m <= 64 ? 1536 : 1024) * 1024)
        return COB_SME_DIRECT;
    if (cob_sme_mid_panel(m, n, k)) return COB_SME_COLUMNS;
    if (k <= max_depth && cob_sme_near_stride(m, n, k, ldb)) return COB_SME_RESIDENT;
    /* The direct transpose holds 768 depth elements. For a wider
       output the second pass over C costs more than packing B once. */
    if (m >= 256 && n > 512 && n <= 2304 && k > 768 && k <= 1152 && k <= max_depth)
        return COB_SME_RESIDENT;
    if (m >= 17 && m <= 48 && n > 2304 && n <= 3072 && ldb % 512 && k <= 384 &&
        (size_t)n * k <= 768 * 1024)
        return COB_SME_DIRECT;
    /* Two or three row tiles can reuse B directly when the whole
       input fits in part of L2. Deeper products stream B instead. */
    if (m >= 17 && n >= 256 && n <= 2304 && k > 768 && cob_sme_direct_panel(m, n, k))
        return COB_SME_DIRECT;
    if (cob_sme_strip_width(m, n, k) < 256) return COB_SME_COLUMNS;
    /* Avoid repeated strided reads of B once the panel outgrows L2
       or its row stride maps the same columns to too few cache sets. */
    if (m >= 17 &&
        (n < 256 || (n <= 512 && ldb % 512 != 0 && (m < 256 || n % 64 != 0)) ||
         (n <= 2304 && (k <= 192 || (ldb % 512 != 0 && k <= 1152))) ||
         /* With only two row tiles, a second read of B from L2 costs
            less than copying it to a new buffer. */
         (m <= 32 && n <= 5120 && ldb % 512 != 0 && k <= 768 && (size_t)n * k <= 1536 * 1024) ||
         (k <= 64 && (size_t)n * k <= 256 * 1024)))
        return COB_SME_DIRECT;
    /* A is consumed many times on wide products. Pack it once when
       the full depth fits in one slice and bounds the workspace. */
    if (m >= 256 && m <= 4096 && n >= 1024 && k >= 128 && k <= max_depth &&
        (n >= 3 * m || (n >= m && (n >= 3072 || (size_t)n * k >= 3 * 1024 * 1024))))
        return COB_SME_COLUMNS;
    if (m >= 32 && n >= 128 && k >= 128 && k <= max_depth && (m >= 256 || n <= 3 * m) &&
        (n <= 2048 || (m >= 1024 && k >= 1024)))
        return COB_SME_RESIDENT;
    /* Reuse a complete slab of A for a wide sequence of B tiles,
       even when several slabs are needed to cover the reduction. */
    if (m > 512 && m <= 2048 && n >= 2304 && k > max_depth) return COB_SME_COLUMNS;
    if (m >= 17 && m <= 512 && n >= 256 && k >= 64 && (m < 256 || n >= 2 * m))
        return COB_SME_COLUMNS;
    /* Outside the wide-output path, balance a deep reduction over
       compact B stripes. This also covers incomplete 64-row blocks. */
    if (m > 512 && n > 1024 && k > 2048) return COB_SME_RESIDENT;
    if (m >= 256 && n >= 128 && k >= 128) return COB_SME_ROWS;
    return COB_SME_PACKED;
}

/* The caller bounds each dimension by 32768 before this test. */
static inline int cob_sme_two_levels(int rows, int cols, int depth)
{
    /* The second level amortizes its three extra half-matrices only
       on large, balanced reductions. Test the harmonic mean without
       rounding, using the bounded dimensions. */
    const size_t r = rows, width = cols, d = depth;
    return !((rows | cols | depth) & 127) && rows >= 4096 && cols >= 4096 && depth >= 4096 &&
           depth <= 16384 && 3 * r * width * d >= 6656 * (r * width + r * d + width * d);
}

#endif
