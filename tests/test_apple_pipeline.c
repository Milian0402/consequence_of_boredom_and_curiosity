/* Independent strides, partial panels, and both sides of the SME buffer
   boundaries. Dyadic inputs keep all products and partial sums exact in
   FP32. Coprime periods allow a cheap check of every output, even at long K. */
#include "cob_gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int check(int m, int n, int k, int pad, int positive)
{
    const int lda = k + 3 * pad, ldb = n + 5 * pad, ldc = n + 7 * pad;
    const size_t na = (size_t)m * lda, nb = (size_t)k * ldb, nc = (size_t)m * ldc;
    float *a = matrix(na), *b = matrix(nb), *c = matrix(nc);
    float *a0 = matrix(na), *b0 = matrix(nb);
    double ref[rows][cols] = {{0}};
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[(size_t)i * lda + p] = value(i % rows, p, positive);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[(size_t)p * ldb + j] = value(j % cols, k - 1 - p, positive);
    memcpy(a0, a, na * sizeof(*a));
    memcpy(b0, b, nb * sizeof(*b));
    for (int i = 0; i < rows && i < m; ++i)
        for (int j = 0; j < cols && j < n; ++j)
            for (int p = 0; p < k; ++p)
                ref[i][j] += (double)a[(size_t)i * lda + p] * b[(size_t)p * ldb + j];

    int ok = 1;
    for (int pass = 0; pass < 2 && ok; ++pass) {
        cob_sgemm_rowmajor(m, n, k, a, lda, b, ldb, c, ldc);
        ok = intact(a, na) && intact(b, nb) && intact(c, nc) && !memcmp(a, a0, na * sizeof(*a)) &&
             !memcmp(b, b0, nb * sizeof(*b));
        for (int i = 0; i < m && ok; ++i) {
            for (int j = 0; j < n && ok; ++j) {
                float actual = c[(size_t)i * ldc + j];
                double expected = ref[i % rows][j % cols];
                if (actual != expected) {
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

int main(void)
{
    const int cases[][3] = {{16, 257, 65},    {17, 256, 64},     {31, 257, 511},   {32, 2048, 512},
                            {33, 577, 255},   {48, 513, 257},    {49, 769, 513},   {63, 512, 1024},
                            {64, 255, 256},   {64, 513, 1025},   {65, 641, 127},   {112, 256, 1025},
                            {113, 512, 129},  {128, 2112, 2049}, {255, 511, 65},   {256, 128, 128},
                            {256, 255, 513},  {256, 256, 256},   {256, 512, 512},  {257, 513, 1023},
                            {257, 514, 1024}, {320, 257, 159},   {511, 1025, 65},  {512, 1024, 127},
                            {513, 577, 161},  {576, 513, 137},   {640, 1024, 256}, {320, 768, 2049},
                            {321, 129, 4097}, {256, 256, 4096},  {273, 513, 2079}, {512, 512, 512}};
    const size_t count = sizeof(cases) / sizeof(*cases);
    for (size_t i = 0; i < count; ++i)
        for (int pad = 0; pad <= 1; ++pad)
            if (!check(cases[i][0], cases[i][1], cases[i][2], pad, 0)) return EXIT_FAILURE;
    /* Multiple output chunks in each direction and a short final K slice. */
    if (!check(513, 129, 8195, 1, 1) || !check(17, 1025, 24577, 1, 1)) return EXIT_FAILURE;
    printf("Apple pipeline passed %zu cases\n", count * 2 + 2);
    return EXIT_SUCCESS;
}
