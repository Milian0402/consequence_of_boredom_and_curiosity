#include <stdlib.h>
#include <string.h>

#if defined(MARCH)
#include "gemm.h"
#elif defined(KIRBY)
extern void kmm_sgemm(int,int,int,float *,int,float *,int,float *,int);
#elif defined(GDB)
extern void row_sgemm(int,int,int,float *,float *,float *);
#endif

void cob_sgemm_rowmajor(int m, int n, int k, const float *a, int lda, const float *b,
                        int ldb, float *c, int ldc)
{
    if (lda != k || n != ldb || n != ldc) abort();
#if defined(MARCH)
    if (m != n || n != k || n % 32 || n < 32 || n > 8192) abort();
    size_t count = sme_packed_b_count(n);
    float *ap = aligned_alloc(128,(size_t)n*n*sizeof(float));
    float *bp = count ? aligned_alloc(128,count*sizeof(float)) : NULL;
    if (!ap || (count && !bp)) abort();
    pack_inputs(n,a,b,ap,bp);
    gemm_sme(n,ap,count ? bp : b,c);
    free(ap);
    free(bp);
#elif defined(KIRBY)
    if ((m | n | k) % 32) abort();
    memset(c,0,(size_t)m*n*sizeof(float));
    kmm_sgemm(m,n,k,(float *)a,lda,(float *)b,ldb,c,ldc);
#elif defined(GDB)
    row_sgemm(m,n,k,(float *)a,(float *)b,c);
#endif
}
