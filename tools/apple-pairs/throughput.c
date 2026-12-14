/* Single-thread instruction and hot panel controls. These perform no
   packing and provide no matrix multiplication API. */
#include <arm_sme.h>
#include <arm_sve.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <sys/qos.h>
#include <time.h>

enum { k = 512, blocks = 16384, repeats = 16, lanes = 16 };
#define MAC4(v, w)                                                                                 \
    do {                                                                                           \
        svmopa_za32_f32_m(0, pg, pg, v, svget4_f32(w, 0));                                         \
        svmopa_za32_f32_m(1, pg, pg, v, svget4_f32(w, 1));                                         \
        svmopa_za32_f32_m(2, pg, pg, v, svget4_f32(w, 2));                                         \
        svmopa_za32_f32_m(3, pg, pg, v, svget4_f32(w, 3));                                         \
    } while (0)

__attribute__((noinline)) __arm_locally_streaming __arm_new("za") static int test(const float *a,
                                                                                  const float *b,
                                                                                  float *out,
                                                                                  int hot)
{
    if (svcntsw() != 16) return 0;
    const svbool_t pg = svptrue_b32();
    const svcount_t all = svptrue_c32();
    const svfloat32x4_t left = svld1_f32_x4(all, a), right = svld1_f32_x4(all, b);
    svzero_za();
    if (hot) {
        for (int iter = 0; iter < blocks; iter++) {
#pragma clang loop unroll_count(2)
            for (size_t p = 0; p < k; p += 4) {
                svfloat32x4_t x = svld1_f32_x4(all, a + 16 * p);
#define TILE(q) MAC4(svget4_f32(x, q), svld1_f32_x4(all, b + 64 * (p + q)))
                TILE(0);
                TILE(1);
                TILE(2);
                TILE(3);
#undef TILE
            }
        }
    } else {
#pragma clang loop unroll_count(4)
        for (size_t p = 0; p < k * blocks; p += 4) {
            MAC4(svget4_f32(left, 0), right);
            MAC4(svget4_f32(left, 1), right);
            MAC4(svget4_f32(left, 2), right);
            MAC4(svget4_f32(left, 3), right);
        }
    }
    for (int i = 0; i < 16; ++i) {
        svst1_hor_za32(0, i, pg, out + 64 * i);
        svst1_hor_za32(1, i, pg, out + 64 * i + 16);
        svst1_hor_za32(2, i, pg, out + 64 * i + 32);
        svst1_hor_za32(3, i, pg, out + 64 * i + 48);
    }
    return 1;
}

int main(void)
{
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)) return 1;
    float *x = aligned_alloc(128, (k * 80 + 1024) * sizeof(float));
    if (!x) return 1;
    float *y = x + 16 * k, *out = y + 64 * k;
    for (unsigned i = 0; i < 16 * k; ++i) x[i] = (i & 1 ? 1.f : -1.f) * 0x1p-10f;
    for (unsigned i = 0; i < 64 * k; ++i) y[i] = (i & 2 ? 1.f : -1.f) * 0x1p-7f;
    puts("iteration,order,panels,GF_s,cpu_us,caller_us,wall_us");
    for (int r = -2; r < 12; r++)
        for (int s = 0; s < 2; s++) {
            int hot = (s + r + 2) % 2;
            uint64_t cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            uint64_t caller = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            for (int t = 0; t < repeats; t++)
                if (!test(x, y, out, hot)) return 1;
            double ns = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - now);
            double us = (clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - caller) * .001;
            double total = (clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu) * .001;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 64; j++)
                    if (out[i * 64 + j] != x[i] * y[j] * (k * blocks)) return 1;
            if (r >= 0)
                printf("%d,%d,%d,%.5f,%.3f,%.3f,%.3f\n", r, s, hot,
                       2048. * blocks * k * repeats / ns, total, us, ns * .001);
        }
    free(x);
    return 0;
}
