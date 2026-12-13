#define EIGEN_DONT_PARALLELIZE
#include <Eigen/Core>
#include <cstdlib>
#ifndef __ARM_FEATURE_SME2
#error Build with SME2 enabled
#endif
extern "C" void cob_sgemm_rowmajor(int m, int n, int k, const float *a, int lda, const float *b,
                                   int ldb, float *c, int ldc)
{
    if (k != lda || n != ldb || n != ldc) std::abort();
    using Mat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<Mat> out(c, m, n);
    out.noalias() = Eigen::Map<const Mat>(a, m, k) * Eigen::Map<const Mat>(b, k, n);
}
