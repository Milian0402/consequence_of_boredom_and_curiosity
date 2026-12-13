/* Keep the existing row-major adapter. The comparison includes products
   above 2^31 operations, so use a 64-bit bound for its size check. */
#define RANK_LIBXSMM_MAX_MNK INT64_MAX
#include "../world-rank/libxsmm/adapter.c"

/* Check that the selected code is a real FP32 kernel with matching strides.
   This runs once per shape, outside timing, before the full numerical check. */
size_t apple_rank_jit(int m, int n, int k)
{
    libxsmm_xmmfunction code;
    code.gemm = kernel_for(m, n, k, k, n, n);
    libxsmm_kernel_info info = {0};
    libxsmm_mmkernel_info gemm = {0};
    if (!code.gemm || libxsmm_get_kernel_info(code.ptr_const, &info) ||
        libxsmm_get_mmkernel_info(code, &gemm) || info.is_reference_kernel ||
        info.kind != LIBXSMM_KERNEL_KIND_MATMUL || gemm.m != (unsigned)n ||
        gemm.n != (unsigned)m || gemm.k != (unsigned)k || gemm.lda != (unsigned)n ||
        gemm.ldb != (unsigned)k || gemm.ldc != (unsigned)n ||
        gemm.iprecision != LIBXSMM_DATATYPE_F32 || gemm.oprecision != LIBXSMM_DATATYPE_F32 ||
        !(gemm.flags & LIBXSMM_GEMM_FLAG_BETA_0))
        return 0;
    return info.code_size;
}
