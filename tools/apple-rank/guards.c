/* Place every row next to an inaccessible page. Exercise this separately
   from the timing harness because mmap and mprotect dominate its cost. */
#include "cob_gemm.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

extern int cob_sgemm_sme_fused_tiles(int, int, int, const float *, int, const float *, int, float *,
                                      int);

struct matrix {
    float *base, *data;
    size_t bytes;
    int stride;
};

static void check(int ok, const char *why)
{
    if (!ok) {
        perror(why);
        exit(EXIT_FAILURE);
    }
}

static float value(int row, int depth, unsigned key)
{
    uint32_t v = key + (unsigned)row * 17113u + (unsigned)depth * 362437u;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    return ((int)((v ^ (v >> 15)) % 15) - 7) * (1.0f / 16);
}

static struct matrix allocate(int rows, int cols, int left, char kind)
{
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t used = (size_t)cols * sizeof(float);
    const size_t pitch = ((used + page - 1) / page + 1) * page;
    const size_t bytes = rows * pitch + page;
    unsigned char *base = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(base != MAP_FAILED, "mmap");
    struct matrix x = {(float *)base, (float *)(base + (left ? page : pitch - used)), bytes,
                       (int)(pitch / sizeof(float))};
    for (int i = 0; i < rows; ++i) {
        void *block = base + (size_t)i * pitch + page;
        check(!mprotect(block, pitch - page, PROT_READ | PROT_WRITE), "mprotect");
        for (int j = 0; j < cols; ++j)
            x.data[(size_t)i * x.stride + j] = kind == 'a'   ? value(i % 5, j, 19)
                                               : kind == 'b' ? value(j % 7, i, 47)
                                                             : NAN;
        if (kind != 'c') check(!mprotect(block, pitch - page, PROT_READ), "mprotect inputs");
    }
    return x;
}

static int product(int m, int n, int k, int left, int direct)
{
    struct matrix a = allocate(m, k, left, 'a'), b = allocate(k, n, left, 'b'),
                  c = allocate(m, n, left, 'c');
    double ref[5][7] = {{0}};
    for (int r = 0; r < 5; ++r)
        for (int j = 0; j < 7; ++j)
            for (int p = 0; p < k; ++p) ref[r][j] += (double)value(r, p, 19) * value(j, p, 47);
    if (direct) {
        check(cob_sgemm_sme_fused_tiles(m, n, k, a.data, a.stride, b.data, b.stride, c.data,
                                         c.stride), "direct fused product");
    } else {
        cob_sgemm_rowmajor(m, n, k, a.data, a.stride, b.data, b.stride, c.data, c.stride);
    }
    int ok = 1;
    for (int i = 0; i < m && ok; ++i)
        for (int j = 0; j < n; ++j)
            if (c.data[(size_t)i * c.stride + j] != (float)ref[i % 5][j % 7]) {
                fprintf(stderr, "mismatch at %d,%d for %d x %d x %d\n", i, j, m, n, k);
                ok = 0;
                break;
            }
    check(!munmap(a.base, a.bytes), "munmap A");
    check(!munmap(b.base, b.bytes), "munmap B");
    check(!munmap(c.base, c.bytes), "munmap C");
    return ok;
}

/* Exercise the transpose workspaces on a caller with a small stack.
   The main thread waits for this worker before continuing. */
static void *small_stack(void *unused)
{
    (void)unused;
    int ok = product(11, 513, 1577, 0, 0) && product(87, 181, 1024, 1, 0);
    const int m = 33, n = 75, k = 2048;
    float *a = malloc(m*k*sizeof(*a)), *b = malloc(k*n*sizeof(*b));
    float *c = malloc(m*n*sizeof(*c));
    check(a && b && c, "small stack test");
    for (int i = 0; i < m*k; ++i) a[i] = 0.75f;
    for (int i = 0; i < k*n; ++i) b[i] = 10923.f/16384;
    cob_sgemm_rowmajor(m, n, k, a, k, b, n, c, n);
    for (int i = 0; i < m*n; ++i)
        if (c[i] != 1024.03125f) ok = 0;
    free(a);
    free(b);
    free(c);
    return ok ? NULL : (void *)"small stack test failed";
}

static void check_stack(void)
{
    pthread_attr_t attr;
    pthread_t caller;
    void *result;
    check(!pthread_attr_init(&attr), "pthread_attr_init");
    check(!pthread_attr_setstacksize(&attr, 64 * 1024), "pthread_attr_setstacksize");
    check(!pthread_create(&caller, &attr, small_stack, NULL), "pthread_create");
    check(!pthread_attr_destroy(&attr), "pthread_attr_destroy");
    check(!pthread_join(caller, &result), "pthread_join");
    if (result) {
        fprintf(stderr, "%s\n", (const char *)result);
        exit(EXIT_FAILURE);
    }
    puts("Passed three products on a 64 KiB stack");
}

int main(void)
{
    check_stack();
    const int shapes[][3] = {
        {6656, 6656, 6656}, {7168, 5632, 8064}, {7424, 6912, 8192}, {3584, 3200, 3841},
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
        {1, 1, 64},        {2, 1, 69},       {4, 1, 79},         {7, 1, 127},
        {8, 1, 129},       {12, 1, 301},     {15, 1, 1537},      {16, 1, 513},
        {31, 1, 63},       {32, 1, 255},     {256, 1, 129},      {255, 1, 4099},
        {513, 3072, 128},  {577, 3363, 137}, {623, 3451, 579},   {840, 3486, 1053},
        {41, 33, 2047},    {48, 47, 2048},   {64, 48, 2049},     {79, 49, 1031},
        {89, 63, 512},     {47, 64, 3073},   {34, 65, 1026},     {76, 80, 2049},
        {65, 81, 1027},    {87, 96, 129},    {113, 97, 1025},    {99, 112, 1741},
        {180, 193, 2213},  {51, 273, 512},   {117, 1295, 556},   {180, 1400, 1104},
        {1, 2, 1},         {1, 63, 255},     {1, 127, 256},      {1, 191, 257},
        {1, 255, 515},     {1, 385, 1031},   {2, 7, 17},         {4, 129, 133},
        {5, 2, 23},        {7, 513, 131},    {7, 4097, 93},      {8, 257, 2051},
        {13, 99, 513},     {16, 190, 1025},  {17, 2, 1},         {17, 15, 34},
        {24, 31, 11},      {27, 32, 63},     {29, 13, 2049},     {32, 16, 15},
        {32, 65, 41},      {33, 27, 1025},   {49, 31, 32},       {33, 255, 7},
        {49, 257, 511},    {57, 2047, 513},  {63, 517, 17},      {64, 255, 257},
        {65, 519, 1033},   {112, 1025, 514}, {113, 1537, 71},    {125, 2049, 2079},
        {137, 193, 92},    {192, 321, 512},  {255, 255, 513},    {256, 129, 1023},
        {257, 513, 511},   {257, 575, 1025}, {257, 639, 2047},   {256, 640, 1024},
        {320, 1153, 512},  {385, 537, 1029}, {513, 2112, 513},   {576, 1088, 2048},
        {640, 1025, 4097}, {769, 463, 256},  {1025, 2049, 1024}, {3104, 3168, 3459}};
    const size_t count = sizeof(shapes) / sizeof(*shapes);
    for (size_t i = 0; i < count; ++i)
        for (int left = 0; left <= 1; ++left)
            if (!product(shapes[i][0], shapes[i][1], shapes[i][2], left, 0)) return EXIT_FAILURE;
    /* Also bypass public input classification to exercise the two-level
       fused path directly with odd numbers of 128-element groups. */
    for (int left = 0; left <= 1; ++left)
        if (!product(7424, 6912, 8064, left, 1)) return EXIT_FAILURE;
    printf("Guard pages passed %zu cases\n", 2 * count + 2);
    return EXIT_SUCCESS;
}
