/* Compact panels placed immediately before or after a protected page.
   Unlike the per-row guard test, these strides reach the compact kernels. */
#include "cob_gemm.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

struct storage {
    unsigned char *start;
    float *data;
    size_t bytes;
};

static struct storage allocate(size_t count, int left)
{
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t bytes = ((count * sizeof(float) + page - 1) / page) * page;
    unsigned char *mem = mmap(NULL, bytes + 2 * page, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (mem == MAP_FAILED || mprotect(mem + page, bytes, PROT_READ | PROT_WRITE)) {
        perror("guarded allocation");
        exit(EXIT_FAILURE);
    }
    float *data = left ? (float *)(mem + page) : (float *)(mem + page + bytes) - count;
    return (struct storage){mem, data, bytes + 2 * page};
}

static void release(struct storage s)
{
    if (munmap(s.start, s.bytes)) {
        perror("munmap");
        exit(EXIT_FAILURE);
    }
}

/* Vary A's magnitudes to exercise ordinary kernels even when long
   reductions check for repeated values. B has sign changes. With
   511 * max(K) < 2^24, all partial sums are exact in FP32. */
static float sample(int i, int d)
{
    uint32_t v = (unsigned)d * 0x9e3779b9u + (unsigned)i * 0x85ebca6bu;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    int sign = (v >> 31) ? -1 : 1;
    return i < 5 ? sign * (1 + (d * 199 + i * 47) % 511) / 1024.f : sign * .5f;
}

/* Place the last packed panel against a guard page. Protect the
   entire data region as well, since callers can reuse the panels. */
static struct storage guarded_copy(const float *data, size_t bytes, int left)
{
    struct storage s = allocate(bytes / sizeof(float), left);
    memcpy(s.data, data, bytes);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    if (mprotect(s.start + page, s.bytes - 2 * page, PROT_READ)) {
        perror("protect packed operand");
        exit(EXIT_FAILURE);
    }
    return s;
}

static int cases;
static void check_inputs(int m, int n, int k, int packed)
{
    double values[5][7] = {{0}};
    for (int p = 0; p < k; ++p)
        for (int r = 0; r < 5; ++r)
            for (int s = 0; s < 7; ++s) values[r][s] += sample(r, p) * sample(s + 5, k - 1 - p);
    for (int left = 0; left < 2; ++left) {
        struct storage a = allocate((size_t)m * k, left);
        struct storage b = allocate((size_t)k * n, left);
        struct storage c = allocate((size_t)m * n, left);
        for (int i = 0; i < m; ++i)
            for (int p = 0; p < k; ++p) a.data[i * k + p] = sample(i % 5, p);
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < n; ++j) b.data[p * n + j] = sample(j % 7 + 5, k - 1 - p);
        cob_packed_a_f32 orig_a = {0}, pa;
        cob_packed_b_f32 orig_b = {0}, pb;
        struct storage x = {0}, y = {0};
        if (packed) {
            if (cob_sgemm_pack_a(&orig_a, m, k, a.data, k) ||
                cob_sgemm_pack_b(&orig_b, k, n, b.data, n))
                exit(EXIT_FAILURE);
            x = guarded_copy(orig_a.data, orig_a.bytes, left);
            y = guarded_copy(orig_b.data, orig_b.bytes, left);
            pa = orig_a;
            pb = orig_b;
            pa.data = x.data;
            pb.data = y.data;
        }
        for (int mode = packed ? 1 : 0; mode <= (packed ? 2 : 0); ++mode) {
            for (int i = 0; i < m * n; ++i) c.data[i] = NAN;
            if (mode == 2)
                cob_sgemm_rowmajor_packed_ab(m, n, k, &pa, &pb, c.data, n);
            else if (mode == 1)
                cob_sgemm_rowmajor_packed_b(m, n, k, a.data, k, &pb, c.data, n);
            else
                cob_sgemm_rowmajor(m, n, k, a.data, k, b.data, n, c.data, n);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < n; ++j)
                    if (c.data[i * n + j] != values[i % 5][j % 7]) {
                        fprintf(stderr, "%dx%dx%d left %d packed %d [%d,%d] got %g expected %g\n",
                                m, n, k, left, mode, i, j, c.data[i * n + j], values[i % 5][j % 7]);
                        exit(EXIT_FAILURE);
                    }
            ++cases;
        }
        if (packed) {
            cob_sgemm_free_packed_a(&orig_a);
            cob_sgemm_free_packed_b(&orig_b);
            release(x);
            release(y);
        }
        release(a);
        release(b);
        release(c);
    }
}

static void check(int m, int n, int k)
{
    check_inputs(m, n, k, 0);
}

/* Force exact signed packing with a nontrivial last row, last column
   and depth tail. All sums are binary fractions representable in FP32. */
static void check_fixed_edges(int m, int n, int k)
{
    for (int left = 0; left < 2; ++left) {
        struct storage a = allocate((size_t)m * k, left);
        struct storage b = allocate((size_t)k * n, left);
        struct storage c = allocate((size_t)m * n, left);
        for (int i = 0; i < m; ++i)
            for (int p = 0; p < k; ++p) a.data[i * k + p] = (123 + i % 6) / 128.f;
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < n; ++j) b.data[p * n + j] = (-128 + j % 3) / 128.f;
        for (int t = 0; t < m * n; ++t) c.data[t] = NAN;
        cob_sgemm_rowmajor(m, n, k, a.data, k, b.data, n, c.data, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                if (c.data[i * n + j] != k * (123 + i % 6) * (-128 + j % 3) / 16384.f) {
                    fprintf(stderr, "Fixed-point edge mismatch at %d x %d x %d\n", m, n, k);
                    exit(EXIT_FAILURE);
                }
        release(a);
        release(b);
        release(c);
        ++cases;
    }
}

/* A real transpose with two incomplete row groups and a depth tail.
   A small non-grid term bypasses the integer path. */
static void check_gram_edges(int m, int k)
{
    double ref[13][13] = {{0}};
    for (int left = 0; left < 2; ++left) {
        struct storage a = allocate((size_t)m * k, left);
        struct storage b = allocate((size_t)k * m, left);
        struct storage c = allocate((size_t)m * m, left);
        for (int p = 0; p < k; ++p) {
            for (int i = 0; i < m; ++i) {
                uint32_t v = (uint32_t)(p + 1) * 0x9e3779b9u + (uint32_t)(i % 13) * 0x85ebca6bu;
                v = (v ^ (v >> 16)) * 0x7feb352du;
                float x = ((int)(v >> 26) - 32) / 128.f;
                if (!p) x += 0x1p-22f;
                a.data[i * k + p] = b.data[p * m + i] = x;
            }
            if (!left)
                for (int i = 0; i < 13; ++i)
                    for (int j = 0; j < 13; ++j)
                        ref[i][j] += (double)a.data[i * k + p] * b.data[p * m + j];
        }
        for (int i = 0; i < m * m; ++i) c.data[i] = NAN;
        cob_sgemm_rowmajor(m, m, k, a.data, k, b.data, m, c.data, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                if (!(fabs(c.data[i * m + j] - ref[i % 13][j % 13]) <= .002)) {
                    fprintf(stderr, "Gram edge mismatch at %d x %d [%d,%d]\n", m, k, i, j);
                    exit(EXIT_FAILURE);
                }
        release(a);
        release(b);
        release(c);
        ++cases;
    }
}

static void *boundaries(void *unused)
{
    (void)unused;
    int ks[] = {1,   2,   4,   6,   15,   17,   31,   32,   63,   64,   65,   127,  128,  191, 192,
                257, 512, 513, 768, 1024, 1216, 2047, 2048, 2049, 2741, 4095, 4096, 4097, 8195};
    int ms[] = {1, 3, 5, 8, 15, 16, 17, 23, 31, 32, 48, 65, 79, 128};
    for (size_t t = 0; t < sizeof(ks) / sizeof(*ks); ++t)
        for (int n = 1; n <= 5; ++n)
            for (size_t i = 0; i < sizeof(ms) / sizeof(*ms); ++i) check(ms[i], n, ks[t]);
    for (int m = 1; m <= 32; ++m)
        for (int n = 1; n <= 32; ++n) {
            check(m, n, 1 + (m + n) % 6);
            check(m, n, 7 + (n * 31 + m * 11) % 25);
        }
    for (int m = 1; m <= 16; ++m)
        for (int n = 63; n <= 257; n += 32) check(m, n, 513 + (m * 347 + n) % 1537);
    /* Unrolled, overlapping loads at the last input element. */
    for (int k = 1; k <= 128; ++k) check(129 + k % 8, 1, k);
    for (int n = 2; n <= 16; ++n)
        for (int k = 1; k <= 32; ++k) check(65 + (11 * n + 7 * k) % 512, n, k);
    /* Last partial group after an even or odd number of ZA tiles. */
    for (int i = 0; i < 32; ++i)
        for (int n = 2; n <= 4; ++n) {
            check(32 + i, n, 33 + (17 * i + n) % 64);
            check(64 + i, n, 129 + (17 * i + n) % 320);
            check(96 + i, n, 1088 - i);
        }
    for (int i = 5; i <= 16; ++i) {
        check(i, 1023 + i % 3, 3543 + i);
        check(i, 2047 + i % 3, 1633 + i);
    }
    for (int groups = 1; groups <= 16; ++groups) {
        check(1, groups * 64 - 1, 511);
        check(1, 1024 + groups * 64 - 3, 601);
    }
    /* Exercise every short final strip and both sides of the dot
       panel and full accumulator boundaries. */
    for (int n = 33; n <= 64; ++n)
        for (int k = 1; k <= 6; ++k) check(1 + (n * 7 + k * 13) % 64, n, k);
    check(16, 46, 1);
    for (int k = 16; k <= 48; ++k) check(32, 32, k);
    for (int n = 2; n <= 8; ++n) {
        check(31, n, 2048 / n);
        check(49, n, 2048 / n + 1);
        check(35, n, 4096 + n);
    }
    for (int m = 1; m <= 8; ++m) {
        check(m, 513, 6145);
        check(m, 257, 16391);
    }
    /* Cover all 64 possible masked loads and transitions between
       64, 32, 16 and fewer active rows in a single call. */
    for (int k = 1025; k <= 1089; ++k) {
        check(127, 1, k);
        check(95, 1, k + 448);
    }
    for (int m = 1; m <= 130; ++m) {
        check(m, 1, 512 - m % 9);
        check(m, 1, 1088 - m % 31);
        check(m, 1, 1536 - m % 65);
    }
    check(3072, 1, 1024);
    /* Short output tiles and partial slabs with the final row or
       column against an inaccessible page. B is bounded by 1/2. */
    for (int i = 1; i <= 16; ++i) {
        check(i, 1, 4095 + i);
        check(16 + i, 1, 8193 - i);
        for (int n = 2; n <= 4; ++n) {
            check(i, n, 127 + i);
            check(i, n, 2048 + i);
            check(i, n, 3072 + i);
            check(i, n, 4097 - i);
            check(i, n, 6145 - i);
            check(i, n, 6144 + i);
            check(i, n, 9728 + i);
            check(i, n, 12528 + i);
        }
    }
    /* Every tail length in the direct FP64 reductions, including
       the interleaved loads for a three-column input. */
    for (int n = 1; n <= 4; ++n) {
        for (int t = 0; t < 16; ++t)
            for (int m = 1; m <= (n == 2 ? 8 : 4); ++m)
                check(m, n, 16384 - t);
    }
    for (int d = 0; d < 64; ++d) check_fixed_edges(128 + d % 16, 128 + d, 512 + (d * 17) % 64);
    /* Mask the last vector for contiguous B and strided A prefixes. */
    check(65, 123, 302);
    check(65, 123, 320);
    check(65, 123, 357);
    check(65, 123, 358);
    check(65, 123, 408);
    check(131, 109, 408);
    for (int d = 0; d < 32; ++d) check_gram_edges(128 + d, 512 + d % 16);
    check_gram_edges(515, 1031);
    /* Both sides of the four-row-tile start, including the last
       width, lockstep A transposes and an accumulating K slab. */
    for (int d = 0; d <= 12; ++d) {
        check(79 + d % 3, 256, 191 + d);
        check(256 + d % 16, 256 + (17 * d) % 64, 192 + d);
        check(515 + d % 16, 319, 2049 + d);
    }
    check(256, 255, 193);
    check(256, 256, 193);
    check(256, 257, 193);
    check(516, 1043, 1024);
    /* Pipeline the short transpose into the final full row tile. */
    for (int h = 1; h <= 16; ++h) {
        check(16 + h, 99, 272 + h);
        check(32 + h, 1088, 320 - h);
    }
    for (int n = 1023; n <= 1025; ++n) {
        check(1, n, 1536);
        check(1, n, 3072);
        check(1, 2 * n, 4097);
    }
    /* An odd number of panel swaps can leave the second buffer
       active at the next depth. Also exhaust the spare tiles used
       to prepare A when there are exactly ten full strips. */
    check(1024, 1028, 4095);
    check(256, 1089, 3071);
    check(80, 640, 3072);
    check(80, 704, 2560);
    check(81, 655, 3072);
    check(96, 531, 2816);
    check(49, 589, 1998);
    check(176, 1500, 1408);
    check(128, 1500, 1280);
    check(583, 1541, 4097);
    check(65, 487, 12347);
    check(113, 715, 2059);
    check(97, 323, 3072);
    check(128, 3072, 513);
    check(515, 235, 2063);
    check(1041, 567, 2561);
    check(533, 2317, 2053);
    check(112, 448, 24448);
    /* The vector tail and direct transpose share a streaming region. */
    for (int m = 17; m <= 20; ++m) {
        check(m, 128, 767);
        check(m + 16, 1117, 219);
        check(m + 32, 1521, 1025);
    }
    /* Three row tiles divide B in twelfths. Exercise both ends of a
       full-width panel and every possible leftover depth. */
    for (int k = 3072; k < 3084; ++k) check(33 + k % 16, 1024 + (k * 17) % 65, k);
    for (int m = 1; m <= 16; ++m) {
        check(m, 65, 1537);
        check(m, 127, 2048);
        check(m, 193, 769);
    }
    check(1, 107, 2351);
    check(2, 323, 2352);
    check(4, 271, 2353);
    check(5, 512, 2369);
    check(14, 513, 2751);
    check(16, 512, 2752);
    check(1, 1025, 1600);
    check(2, 513, 1601);
    check(4, 511, 2048);
    for (int i = 0; i < 16; ++i) {
        check(8 + i % 9, 65 + i, 497 + i);
        check(16 - i % 9, 512 - i, 1024 + i);
    }
    for (int i = 0; i <= 48; ++i) {
        check(5 + i % 12, 65 + i, 193 + i);
        check(16 - i % 10, 129 + i, 768 + i);
    }
    for (int n = 16; n <= 65; ++n) {
        check(2, n, 409 + n % 4);
        check(3, n, 832 + n % 4);
        check(4, n, 1408 + n % 4);
        check(2 + n % 3, n, 1952 - n % 4);
        check(4 - n % 3, n, 3200 - n % 4);
    }
    check(17, 512, 193);
    check(129, 1024, 768);
    check(64, 2048, 768);
    check(65, 2048, 512);
    check(129, 1536, 682);
    check(384, 510, 384);
    check(385, 513, 513);
    check(401, 1023, 768);
    check(402, 1538, 392);
    check(403, 2049, 401);
    check(35, 700, 2048);
    check(35, 1500, 2560);
    check(34, 1537, 2179);
    check(20, 1851, 1427);
    check(37, 2323, 285);
    check(75, 387, 1301);
    check(177, 268, 2371);
    /* Packed B and AB. Include unaligned C and an odd final term. */
    for (int r = 0; r < 32; ++r) check_inputs(32 + r, 64 + (r * 7) % 32, 16 + (r * 5) % 32, 1);
    for (int k = 4095; k <= 4097; ++k) {
        check_inputs(129, 71, k, 1);
        check_inputs(63, 18, k, 1);
    }
    check_inputs(97, 63, 8193, 1);
    check_inputs(512, 128, 4608, 1);
    check_inputs(1024, 192, 2305, 1);
    check_inputs(128, 1024, 3072, 1);
    return NULL;
}

int main(void)
{
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2p1", &sme, &size, NULL, 0) || !sme)
        return EXIT_FAILURE;
    pthread_attr_t attr;
    pthread_t thread;
    if (pthread_attr_init(&attr) || pthread_attr_setstacksize(&attr, 65536) ||
        pthread_create(&thread, &attr, boundaries, NULL) || pthread_join(thread, NULL) ||
        pthread_attr_destroy(&attr)) {
        fputs("Could not run stack test\n", stderr);
        return EXIT_FAILURE;
    }
    printf("Compact guards passed %d products on a 64 KiB caller stack\n", cases);
    return EXIT_SUCCESS;
}
