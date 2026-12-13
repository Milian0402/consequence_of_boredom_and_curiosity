/* Independent strides, partial panels, and both sides of the SME buffer
   boundaries. Small dyadic inputs keep the mixed and positive sums exact in
   FP32. Coprime periods allow a cheap check of every output, even at long K. */
#include "cob_gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

extern int cob_sgemm_sme_fused_tiles(int, int, int, const float *, int, const float *, int, float *,
                                     int);

enum fixture { MIXED, POSITIVE, PARALLEL, FUSED, PERIODIC, NEAR_ONE, SEPARATE, SWAPPED, BANDS, SPLIT_ROWS };

enum { rows = 17, cols = 19, guard = 29 };

static float *matrix(size_t size)
{
    float *p = malloc((size + 2 * guard) * sizeof(*p));
    if (!p) exit(EXIT_FAILURE);
    for (size_t i = 0; i < size + 2 * guard; ++i) p[i] = NAN;
    return p + guard;
}

static int intact(const float *p, size_t size)
{
    for (int i = 0; i < guard; ++i)
        if (!isnan(p[i - guard]) || !isnan(p[size + i])) return 0;
    return 1;
}

static float value(int i, int p, int positive)
{
    int v = (p * (13 + i) + 71 * i + p / 23) % 15;
    return (v - (positive ? 0 : 7)) / 16.0f;
}

static float operand(enum fixture kind, int index, int p, int k, int right)
{
    switch (kind) {
    case NEAR_ONE:
        return right ? (k > 1024 ? 1.f - 0x1p-19f : 1.f - 0x1p-17f) : 1.f;
    case SEPARATE:
    case SWAPPED:
        if (right == (kind == SEPARATE)) return p < k / 2 ? 1.f : 0.f;
        return p < k / 2 ? 0x1p-15f : 1.f;
    case SPLIT_ROWS:
        if (right) return p < k / 2 ? 0.f : 1.f - 0x1p-17f;
        return (index == 7) == (p < k / 2) ? 1.f : 0.f;
    case BANDS:
        if (right) return p < k / 2 ? .25f : (float)(-.25 / .35);
        return p < k / 2 ? 1.f : .35f;
    case PARALLEL:
        return right ? 10923.f / 16384 : .75f;
    case PERIODIC:
        if (right) return (p % 2 ? -10923.f : 10923.f) / 16384;
        return p % 4 == 1 ? 0.f : (p % 2 ? -.75f : .75f);
    default:
        return value(index, right ? k - 1 - p : p, kind == POSITIVE);
    }
}

static int check(int m, int n, int k, int pad, enum fixture kind)
{
    const int lda = k + 3 * pad, ldb = n + 5 * pad, ldc = n + 7 * pad;
    const size_t na = (size_t)m * lda, nb = (size_t)k * ldb, nc = (size_t)m * ldc;
    float *a = matrix(na), *b = matrix(nb), *c = matrix(nc);
    float *a0 = matrix(na), *b0 = matrix(nb);
    double ref[rows][cols] = {{0}};
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
            a[(size_t)i * lda + p] = operand(kind, i % rows, p, k, 0);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j)
            b[(size_t)p * ldb + j] = operand(kind, j % cols, p, k, 1);
    memcpy(a0, a, na * sizeof(*a));
    memcpy(b0, b, nb * sizeof(*b));
    for (int i = 0; i < rows && i < m; ++i)
        for (int j = 0; j < cols && j < n; ++j)
            for (int p = 0; p < k; ++p)
                ref[i][j] += (double)a[(size_t)i * lda + p] * b[(size_t)p * ldb + j];

    int ok = 1;
    for (int pass = 0; pass < 2 && ok; ++pass) {
        if (kind == FUSED) {
            if (!cob_sgemm_sme_fused_tiles(m, n, k, a, lda, b, ldb, c, ldc)) {
                ok = 0;
                break;
            }
        } else {
            cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
        }
        ok = intact(a, na) && intact(b, nb) && intact(c, nc) && !memcmp(a, a0, na * sizeof(*a)) &&
             !memcmp(b, b0, nb * sizeof(*b));
        for (int i = 0; i < m && ok; ++i) {
            for (int j = 0; j < n && ok; ++j) {
                float actual = c[(size_t)i * ldc + j];
                double expected = ref[i % rows][j % cols];
                if (kind == PERIODIC || kind == NEAR_ONE || kind == BANDS
                        ? !(fabs(actual - expected) <= .002)
                        : actual != (float)expected) {
                    fprintf(stderr, "at (%d,%d) got %g, expected %g\n", i, j, actual, expected);
                    ok = 0;
                }
            }
            for (int j = n; j < ldc; ++j)
                if (!isnan(c[(size_t)i * ldc + j])) ok = 0;
        }
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    free(a0 - guard);
    free(b0 - guard);
    if (!ok) fprintf(stderr, "SME pipeline failed on %d x %d x %d, pad %d\n", m, n, k, pad);
    return ok;
}

/* M4 must not contaminate the subtraction M1 - M2 in C22. With the
   identity on the left, check every entry, including off-diagonal zeros.
   Moving the large term to B11 also checks the public sparse fallback. */
static int check_cancellation(void)
{
    enum { n = 2560, h = n / 2, ld = n + 3 };
    const size_t size = (size_t)n * ld;
    float *a = matrix(size), *b = matrix(size), *c = matrix(size);
    for (int i = 0; i < n; ++i) {
        memset(a + i * ld, 0, n * sizeof(float));
        memset(b + i * ld, 0, n * sizeof(float));
        a[i * ld + i] = 1.f;
    }
    b[h * ld + h] = 1.f;
    int ok = 1;
    for (int pass = 0; pass < 3 && ok; ++pass) {
        b[h * ld] = pass == 2 ? 0.f : 0x1p26f;
        b[0] = pass == 2 ? 0x1p26f : 0.f;
        for (size_t i = 0; i < size; ++i) c[i] = NAN;
        if (pass == 0)
            ok = cob_sgemm_sme_fused_tiles(n, n, n, a, ld, b, ld, c, ld);
        else
            cob_sgemm_rowmajor(n, n, n, a, ld, b, ld, c, ld);
        for (int i = 0; i < n && ok; ++i) {
            for (int j = 0; j < ld; ++j) {
                size_t pos = (size_t)i * ld + j;
                if (j < n ? c[pos] != b[pos] : !isnan(c[pos])) {
                    fprintf(stderr, "Cancellation test %d at (%d,%d) got %g, expected %g\n", pass,
                            i, j, c[pos], b[pos]);
                    ok = 0;
                    break;
                }
            }
        }
        ok = ok && intact(a, size) && intact(b, size) && intact(c, size);
    }
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

/* A single occupied row can escape the correlation sample. The product
   of these dyadic fractions is exact over a 1024-term sum in FP32. */
static int check_isolated_row(void)
{
    enum { n = 256, k = 2048 };
    float *a = matrix(n * k), *b = matrix(k * n), *c = matrix(n * n);
    memset(a, 0, n * k * sizeof(float));
    for (int j = 0; j < k; ++j) a[j] = 5.f / 16;
    for (int j = 0; j < k * n; ++j) b[j] = 3277.f / 16384;
    cob_sgemm_rowmajor(n, n, k, a, k, b, n, c, n);
    int ok = intact(a, n * k) && intact(b, k * n) && intact(c, n * n);
    for (int i = 0; i < n * n && ok; ++i)
        if (c[i] != (i < n ? 128.0078125f : 0.f)) ok = 0;
    if (!ok) fprintf(stderr, "Isolated row first entry %.9g, expected 128.0078125\n", c[0]);
    free(a - guard);
    free(b - guard);
    free(c - guard);
    return ok;
}

int main(void)
{
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2p1", &sme, &size, NULL, 0) || !sme) {
        puts("Skipping Apple pipeline tests on a CPU without SME2.1");
        return EXIT_SUCCESS;
    }
    if (!check_isolated_row() || !check_cancellation()) return EXIT_FAILURE;
    const int cases[][3] = {
        {8, 8, 4},         {8, 8, 64},        {8, 16, 24},       {8, 32, 16},
        {16, 8, 32},       {16, 16, 12},      {16, 16, 17},      {16, 16, 20},
        {24, 8, 20},       {24, 16, 8},       {32, 32, 4},       {32, 32, 8},
        {2, 2, 9},         {2, 16, 16},       {3, 32, 48},       {4, 33, 47},
        {5, 47, 42},       {9, 15, 13},       {15, 48, 48},      {16, 2, 47},
        {17, 16, 48},      {32, 9, 41},       {33, 13, 14},      {48, 16, 47},
        {3, 15, 1363},     {4, 64, 4095},     {9, 31, 513},      {16, 63, 512},
        {16, 16, 16},      {16, 80, 48},      {32, 96, 32},      {47, 48, 47},
        {48, 32, 64},      {64, 16, 128},     {80, 80, 80},      {96, 96, 96},
        {112, 208, 112},   {160, 192, 32},    {224, 112, 16},    {256, 464, 128},
        {17, 3135, 187},   {31, 3487, 307},   {32, 3904, 368},   {30, 4096, 369},
        {22, 5119, 306},   {24, 5121, 299},   {29, 3005, 523},   {32, 3005, 524},
        {255, 689, 769},   {256, 689, 768},   {256, 689, 769},    {257, 1026, 689},
        {544, 523, 1802},  {350, 738, 788},   {271, 2303, 1152},  {273, 2305, 1153},
        {97, 4096, 16},    {256, 2048, 64},   {385, 4095, 173},   {144, 3072, 192},
        {1024, 1536, 86},  {73, 4097, 193},   {277, 1535, 127},   {144, 3071, 15},
        {512, 2048, 512},  {1024, 1024, 1024}, {1025, 1473, 1539}, {768, 3136, 1665},
        {369, 896, 1321},  {512, 801, 1479},   {512, 481, 1913},   {445, 1055, 2115},
        {515, 1025, 2333}, {641, 1040, 2047},  {190, 545, 889},    {208, 1041, 2476},
        {1, 1, 64},        {2, 1, 69},         {4, 1, 79},        {7, 1, 127},
        {8, 1, 129},       {12, 1, 301},       {15, 1, 1537},     {16, 1, 513},
        {31, 1, 63},       {32, 1, 255},       {256, 1, 129},     {255, 1, 4099},
        {513, 3072, 128},  {577, 3363, 137},   {623, 3451, 579},  {840, 3486, 1053},
        {41, 33, 2047},    {48, 47, 2048},     {64, 48, 2049},    {79, 49, 1031},
        {89, 63, 512},     {47, 64, 3073},     {34, 65, 1026},    {76, 80, 2049},
        {65, 81, 1027},    {87, 96, 129},      {113, 97, 1025},   {99, 112, 1741},
        {180, 193, 2213},  {51, 273, 512},     {117, 1295, 556},  {180, 1400, 1104},
        {1, 63, 3},        {1, 64, 15},        {1, 65, 256},      {1, 127, 257},
        {1, 129, 511},     {1, 191, 512},      {1, 192, 513},     {1, 193, 5},
        {1, 255, 39},      {1, 256, 511},      {1, 257, 1024},    {1, 355, 4101},
        {1, 479, 257},     {5, 65, 2059},      {7, 4095, 1025},   {16, 1047, 4097},
        {1, 2, 1},         {1, 15, 3},         {1, 17, 4},        {2, 2, 7},
        {3, 127, 7},       {4, 257, 4},        {4, 33, 127},      {5, 2, 128},
        {5, 17, 77},       {6, 4096, 128},     {7, 15, 257},      {8, 31, 9},
        {12, 32, 1},       {16, 7, 33},        {16, 65, 215},     {17, 2, 1},
        {31, 3, 7},        {32, 7, 16},        {33, 16, 15},      {99, 15, 2047},
        {103, 16, 2048},   {37, 11, 2051},     {32, 17, 17},      {33, 18, 8},
        {97, 23, 1023},    {127, 31, 1024},    {128, 32, 1029},   {41, 33, 1},
        {209, 191, 3},     {128, 1024, 7},     {1024, 576, 1536}, {513, 1089, 769},
        {512, 513, 1536},  {1025, 2049, 1024}, {512, 639, 768},   {497, 640, 1025},
        {17, 16, 8},       {17, 33, 23},       {31, 64, 15},      {32, 65, 16},
        {33, 16, 513},     {47, 47, 48},       {48, 48, 48},      {49, 47, 45},
        {81, 93, 82},      {137, 193, 92},     {97, 97, 97},      {51, 255, 255},
        {52, 1024, 511},   {48, 513, 31},      {32, 1024, 513},   {67, 1024, 511},
        {191, 2048, 33},   {320, 1153, 512},   {321, 1793, 513},  {321, 2049, 513},
        {320, 1024, 1024}, {320, 1025, 2049},  {513, 2112, 513},  {320, 4097, 287},
        {576, 1088, 2048}, {129, 385, 576},    {16, 257, 65},     {17, 256, 64},
        {31, 257, 511},    {32, 2048, 512},    {33, 577, 255},    {48, 513, 257},
        {49, 769, 513},    {63, 512, 1024},    {64, 255, 256},    {64, 513, 1025},
        {65, 641, 127},    {112, 256, 1025},   {113, 512, 129},   {128, 2112, 2049},
        {255, 511, 65},    {256, 128, 128},    {256, 255, 513},   {256, 256, 256},
        {256, 512, 512},   {257, 513, 1023},   {257, 514, 1024},  {320, 257, 159},
        {511, 1025, 65},   {512, 1024, 127},   {513, 577, 161},   {576, 513, 137},
        {640, 1024, 256},  {320, 768, 2049},   {321, 129, 4097},  {256, 256, 4096},
        {273, 513, 2079},  {512, 512, 512}};
    const size_t count = sizeof(cases) / sizeof(*cases);
    for (size_t i = 0; i < count; ++i)
        for (int pad = 0; pad <= 1; ++pad)
            if (!check(cases[i][0], cases[i][1], cases[i][2], pad, MIXED)) return EXIT_FAILURE;
    /* The dot can be small even when each quadrant forms large sums.
       Reversing the operands changes which output quadrants lose bits. */
    if (!check(2560, 2560, 2560, 1, SEPARATE) || !check(2560, 2560, 2560, 0, SWAPPED) ||
        !check(4096, 4096, 4096, 1, BANDS))
        return EXIT_FAILURE;
    /* The first sampled row is disjoint. The others need the wider sum. */
    if (!check(768, 768, 1536, 0, SPLIT_ROWS)) return EXIT_FAILURE;
    /* The former lower bound skipped these nearly constant sums. */
    if (!check(17, 64, 511, 1, NEAR_ONE) || !check(5, 37, 447, 0, NEAR_ONE) ||
        !check(256, 1, 4095, 0, NEAR_ONE))
        return EXIT_FAILURE;
    /* Multiple output chunks in each direction and a short final K slice. */
    if (!check(513, 129, 8195, 1, POSITIVE) || !check(17, 1025, 24577, 1, POSITIVE))
        return EXIT_FAILURE;
    /* Each term is 0.5 + 2^-16. A naive 1024-term sum loses half the
       increments. Cross both boundaries of the wider workspace. */
    if (!check(17, 128, 4096, 1, PARALLEL) || !check(513, 515, 1025, 1, PARALLEL))
        return EXIT_FAILURE;
    /* Coherence checks also cover a single dot and long, thin products. */
    if (!check(1, 1, 65536, 1, PARALLEL) || !check(1, 128, 65536, 1, PARALLEL) ||
        !check(512, 32, 32768, 1, PARALLEL))
        return EXIT_FAILURE;
    /* Every fourth term vanishes. Paired sign changes keep the other
       products positive and expose excessive rounding in long panels. */
    if (!check(65, 253, 3752, 1, PERIODIC) || !check(256, 512, 5551, 0, PERIODIC) ||
        !check(32, 127, 2112, 0, PERIODIC))
        return EXIT_FAILURE;
    /* Exercise the fused leaf directly as well as the public selection.
       Odd-sized quadrants, separate strides and more than one K and N block. */
    if (!check(130, 192, 3072, 1, FUSED) || !check(374, 416, 3074, 0, FUSED) ||
        !check(254, 1024, 130, 1, FUSED) || !check(256, 1024, 128, 1, FUSED) ||
        !check(258, 1026, 130, 1, FUSED) || !check(292, 1538, 262, 1, FUSED) ||
        !check(514, 2016, 2114, 0, FUSED) || !check(512, 2050, 4098, 1, FUSED) ||
        !check(66, 130, 258, 1, FUSED) || !check(3110, 3150, 3090, 1, FUSED) ||
        !check(3104, 3168, 3459, 1, MIXED) || !check(3075, 3079, 3081, 1, MIXED))
        return EXIT_FAILURE;
    printf("Apple pipeline passed %zu cases\n", count * 2 + 33);
    return EXIT_SUCCESS;
}
