/* Sample input pairs for the Apple and HK15 reduction strategies. */

/* Sample a few row/column pairs at common depth positions. Test squared
   cosines to avoid square roots. Highly aligned inputs can round in the
   same direction repeatedly, even in a classical product. This is a risk
   estimate, not a forward-error bound. */
enum cob_dot_pattern {
    COB_DOTS_MIXED, COB_DOTS_COHERENT, COB_DOTS_PARALLEL, COB_DOTS_SPARSE, COB_DOTS_LINES,
    COB_DOTS_PENDING
};

/* An unsampled line can make even and odd partial sums large
   with opposite signs. With 64 samples, use the wide sum if one
   operand alone shows twice the usual repeat count and an RMS
   magnitude of at least one half. */
static inline int cob_heavy_repeats(int repeats, double norm)
{
    return repeats >= 24 && norm >= 16.;
}

/* On small vector products specializing the fixed sampling dimensions
   saves a substantial part of the call. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline enum cob_dot_pattern cob_sample_dots(int m, int n, int k,
    const float* a, int lda, const float* b, int ldb, int lines, int depths, int check_depth)
{
    if (m < 1 || n < 1 || k < depths) return COB_DOTS_MIXED;
    const int rows = cob_min_i32(m, lines), cols = cob_min_i32(n, lines);
    const int required = cob_min_i32(4, rows * cols);
    /* Avoid measuring only one phase of a periodic input. For the
       Apple depth check, pick one position within each equal stratum.
       The HK15 check keeps its midpoint rule. */
    int picks[64];
    /* Alternating magnitudes can accumulate the same rounding error even
       when the cosine is small. Track repeats amongst the previous two
       samples. Ignore zeros and leave the HK15 midpoint test unchanged. */
    const int check_repeats = check_depth && k >= 512;
    /* Require more evidence in the longer sample. A few matching
       magnitudes are common even in independent low-precision data. */
    const int repeat_limit = depths == 64 ? 12 : 2;
    int repeats_b[16] = {0};
    double previous_b[16] = {0}, previous2_b[16] = {0};
    double rhs[64][16], norm_b[16] = {0}, abs_b[16] = {0};
    for (int t = 0; t < depths; ++t) {
        const uint32_t mix = (t + 1u) * UINT32_C(0x9e3779b9);
        const int p = check_depth
            ? (int)((size_t)t*k/depths + (((uint64_t)mix * (k/depths)) >> 32))
            : (int)((size_t)(2*t+1)*k/(2*depths));
        picks[t] = p;
        for (int j = 0; j < cols; ++j) {
            const int col = (int)((size_t)(2*j+1)*n/(2*cols));
            const double y = b[(size_t)p*ldb+col];
            rhs[t][j] = y;
            norm_b[j] += y*y;
            if (check_repeats) {
                const double magnitude = __builtin_fabs(y);
                repeats_b[j] += magnitude > 0 &&
                    (magnitude == previous_b[j] || magnitude == previous2_b[j]);
                previous2_b[j] = previous_b[j];
                previous_b[j] = magnitude;
            }
            if (check_depth && depths == 64) abs_b[j] += __builtin_fabs(y);
        }
    }
    int hits = 0, parallel = 0, aligned = 0, sparse_rows = 0;
    /* Look for cancellation between regions of a large product. */
    const int inspect = check_depth && depths == 64 &&
        ((m >= 768 && n >= 768) || (m <= 4 && n >= 128 && k >= 4096));
    int disjoint = 0, biased = 0;
    for (int i = 0; i < rows; ++i) {
        double previous[16] = {0}, block_sum[16] = {0};
        const int row = (int)((size_t)(2*i+1)*m/(2*rows));
        const float* lhs = a+(size_t)row*lda;
        double previous_a = 0., previous2_a = 0.;
        int repeats_a = 0;
        double dot[16] = {0}, overlap[16] = {0}, abs_a = 0., norm_a = 0.;
        for (int t = 0; t < depths; ++t) {
            const double x = lhs[picks[t]];
            norm_a += x*x;
            if (check_repeats) {
                const double magnitude = __builtin_fabs(x);
                repeats_a += magnitude > 0 &&
                    (magnitude == previous_a || magnitude == previous2_a);
                previous2_a = previous_a;
                previous_a = magnitude;
            }
            if (check_depth && depths == 64) abs_a += __builtin_fabs(x);
            for (int j = 0; j < cols; ++j) dot[j] += x*rhs[t][j];
            if (inspect) {
                for (int j = 0; j < cols; ++j)
                    overlap[j] += __builtin_fabs(x)*__builtin_fabs(rhs[t][j]);
                if (t % 4 == 3) {
                    for (int j = 0; j < cols; ++j) {
                        block_sum[j] += __builtin_fabs(dot[j] - previous[j]);
                        previous[j] = dot[j];
                    }
                }
            }
        }
        if (check_depth && depths == 64 && cob_heavy_repeats(repeats_a, norm_a))
            return COB_DOTS_PARALLEL;
        /* A short active prefix may dominate the entire product. The
           squared L1/L2 ratio estimates how many samples carry weight. */
        sparse_rows += norm_a == 0. || (check_depth && depths == 64 &&
            abs_a*abs_a <= 0.20*depths*norm_a);
        for (int j = 0; j < cols; ++j) {
            const double sq = dot[j]*dot[j], norms = norm_a*norm_b[j];
            /* A and B can put almost all their weight on different
               parts of K. Strassen can then lose the small product as
               it forms sums of quadrants, before any accumulation. */
            if (inspect && overlap[j]*overlap[j] < 0.0625*norms) ++disjoint;
            /* A dot can be small overall while each shorter group
               accumulates with one sign. Measure the share of absolute
               product mass left after cancellation within each group. */
            if (inspect && block_sum[j] > 0.75*overlap[j]) ++biased;
            if (sq > 0.25*norms) ++hits;
            if (check_depth && (sq > 0.0625*norms || sq > 0.01*depths*depths)) ++aligned;
            /* Oppositely signed blocks can cancel in the sampled dot
               while rounding coherently inside each subproduct. Detect
               low variation in both magnitudes via mean^2 / mean square.
               The absolute sums are zero outside the long Apple check. */
            const int uniform = abs_a*abs_a > 0.92*depths*norm_a &&
                abs_b[j]*abs_b[j] > 0.92*depths*norm_b[j];
            const int repeated = repeats_a >= repeat_limit && repeats_b[j] >= repeat_limit;
            if ((sq > 0.81*norms || uniform || repeated) && ++parallel == required)
                return COB_DOTS_PARALLEL;
        }
    }
    /* A disjoint region may still contain contributions of one sign
       at full scale over a short portion of the reduction. */
    if (disjoint >= required) return COB_DOTS_SPARSE;
    /* Mostly empty matrices can have isolated entries on radically
       different scales. Sampled zeros tell us little about the other
       rows and columns. Use the same wider sums on either orientation. */
    if (check_depth) {
        int sparse_cols = 0;
        for (int j = 0; j < cols; ++j) {
            if (depths == 64 && cob_heavy_repeats(repeats_b[j], norm_b[j]))
                return COB_DOTS_PARALLEL;
            sparse_cols += norm_b[j] == 0. || (depths == 64 &&
                abs_b[j]*abs_b[j] <= 0.20*depths*norm_b[j]);
        }
        if (sparse_rows * 2 >= rows || sparse_cols * 2 >= cols) return COB_DOTS_SPARSE;
    }
    if (inspect && biased*8 >= rows*cols) return COB_DOTS_COHERENT;
    /* With many terms even moderate correlation can bias an entire
       tile. Vector products have few independent samples, so use
       shorter reductions unconditionally at the longest depths. */
    const int long_vector = m <= 4 && k >= 4096 && (n < 128 || k > 32768);
    if (check_depth && k >= 2048 && (aligned*4 >= rows*cols || long_vector))
        return COB_DOTS_COHERENT;
    return hits >= required ? COB_DOTS_COHERENT : COB_DOTS_MIXED;
}
