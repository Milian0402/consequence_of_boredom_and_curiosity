/* Force failure of the large workspace request. Only the separately
   compiled test leaf substitutes this function for aligned_alloc. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int cob_sgemm_sme_fused_tiles(int, int, int, const float *, int, const float *, int, float *,
                                      int);

static size_t first, second;
static unsigned attempts;

void *retry_alloc(size_t alignment, size_t bytes)
{
    if (++attempts == 1) {
        first = bytes;
        return NULL;
    }
    second = bytes;
    return aligned_alloc(alignment, bytes);
}

int main(void)
{
    const int n = 6656;
    const size_t count = (size_t)n * n;
    float *a = calloc(count, sizeof(float)), *b = malloc(count * sizeof(float));
    float *c = calloc(count, sizeof(float));
    int ok = 0;
    if (!a || !b || !c) {
        perror("workspace retry test");
        goto done;
    }
    for (int i = 0; i < n; ++i) a[(size_t)i * n + i] = 1;
    for (size_t j = 0; j < count; ++j)
        b[j] = (float)((int)(((j * 712267705ULL) ^ (j >> 12)) % 19) - 9) * .25f;

    if (!cob_sgemm_sme_fused_tiles(n, n, n, a, n, b, n, c, n) || attempts != 2 || second >= first) {
        fprintf(stderr, "expected a smaller successful allocation after failure\n");
        goto done;
    }
    for (size_t j = 0; j < count; ++j) {
        if (c[j] != b[j]) {
            fprintf(stderr, "retry mismatch at %zu, got %g, expected %g\n", j, c[j], b[j]);
            goto done;
        }
    }
    printf("Rejected %zu bytes, retried with %zu bytes, %zu entries exact\n", first, second, count);
    ok = 1;
done:
    free(a);
    free(b);
    free(c);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
