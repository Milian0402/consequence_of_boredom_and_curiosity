/* Fixed, non-pipelined fastmm plans. Keep the project's generated
   programs, executor, scratch reuse and Accelerate leaves. Run each
   pass in order on the caller, with no streams or GPU work. */
#include "serial.h"
#include "fmm.c"

static void product(const int *plan, int m, int n, int k, const float *a, int lda, const float *b,
                    int ldb, float *c, int ldc)
{
    if (m != n || n != k || m <= 0 || m % 36 || m > 13824 ||
        lda != k || ldb != n || ldc != n ||
        BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED)
        abort();
    shape_t shape = sq(m);
    pthread_mutex_lock(&api_lock);
    const size_t bytes = plan_work(plan, shape) * sizeof(float);
    if (bytes > api_ws_bytes) {
        free(api_ws);
        if (posix_memalign(&api_ws, 16384, bytes)) abort();
        api_ws_bytes = bytes;
    }
    execf(plan, shape, a, lda, b, ldb, c, ldc, (float *)api_ws, NULL);
    pthread_mutex_unlock(&api_lock);
}

#define METHOD(name, ...)                                                                        \
    void name(int m, int n, int k, const float *a, int lda, const float *b, int ldb, float *c,   \
              int ldc)                                                                           \
    {                                                                                            \
        const int plan[PLAN_MAX] = {__VA_ARGS__, LV_G, LV_NONE};                                 \
        product(plan, m, n, k, a, lda, b, ldb, c, ldc);                                          \
    }

METHOD(sw, LV_SW)
METHOD(twosw, LV_SW, LV_SW)
METHOD(d48, LV_D48)
METHOD(r336, LV_R336)
METHOD(r363, LV_R363)
METHOD(r633, LV_R633)
METHOD(r363633, LV_R363, LV_R633)
METHOD(r363363, LV_R363, LV_R363)
