/* Throughput of 3 vector FMLA forms, with and without moving data. */
#include <arm_sme.h>
#include <arm_sve.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <sys/qos.h>
#include <time.h>
enum { n = 64 * 16, steps = 32768, repeats = 8 };
#define ADD1(q) svmla_za32_f32_vg1x4(q, x, weight)
#define ADD2(q) svmla_single_za32_f32_vg1x4(q, x, svget4_f32(weight, 0))
#define ADD3(q) svmla_lane_za32_f32_vg1x4(q, x, svget4_f32(weight, 0), 0)
#define LOOP(op, load)                                                                             \
    do {                                                                                           \
        for (int iter = 0; iter < steps; iter++) {                                                 \
            if (load) __asm__ volatile("" ::: "memory");                                           \
            _Pragma("clang loop unroll(full)") for (int p = 0; p < 16; ++p)                        \
            {                                                                                      \
                svfloat32x4_t x = load ? svld1_f32_x4(all, a + (size_t)p * 64) : left;             \
                op(p);                                                                             \
            }                                                                                      \
        }                                                                                          \
    } while (0)
__attribute__((noinline)) __arm_locally_streaming __arm_new("za") static int trace(
    const float *a, const float *b, float *out, int hot, int task)
{
    if (svcntsw() != 16) return 0;
    const svcount_t all = svptrue_c32();
    const svfloat32x4_t left = svld1_f32_x4(all, a), weight = svld1_f32_x4(all, b);
    svzero_za();
    if (hot) {
        if (task == 0)
            LOOP(ADD1, 1);
        else if (task == 1)
            LOOP(ADD2, 1);
        else
            LOOP(ADD3, 1);
    } else {
        if (task == 0)
            LOOP(ADD1, 0);
        else if (task == 1)
            LOOP(ADD2, 0);
        else
            LOOP(ADD3, 0);
    }
    for (int i = 0; i < 16; ++i) svst1_f32_x4(all, out + i * 64, svread_za32_f32_vg1x4(i));
    return 1;
}
int main(void)
{
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)) return 1;
    float *a = aligned_alloc(128, (n * 2 + 64) * sizeof(float));
    if (!a) return 1;
    float *b = a + n, *out = b + 64;
    for (unsigned i = 0; i < n; ++i) a[i] = (i & 1 ? 1.f : -1.f) * 0x1p-10f;
    for (unsigned i = 0; i < 64; i++) b[i] = 0x1p-5f;
    puts("iteration,order,load,form,GF_s,cpu_us,caller_us,wall_us");
    for (int r = -3; r < 12; r++)
        for (int s = 0; s < 6; s++) {
            int id = (r + 6 + s) % 6, hot = id / 3, task = id % 3;
            uint64_t cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            uint64_t caller = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            for (int t = 0; t < repeats; t++)
                if (!trace(a, b, out, hot, task)) return 1;
            double ns = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - now);
            double us = (clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - caller) * .001;
            double total = (clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu) * .001;
            for (int i = 0; i < n; i++)
                if (out[i] != a[i] * b[0] * steps) return 1;
            if (r >= 0)
                printf("%d,%d,%d,%d,%.5f,%.3f,%.3f,%.3f\n", r, s, hot, task,
                       2. * n * steps * repeats / ns, total, us, ns * .001);
        }
    free(a);
    return 0;
}
