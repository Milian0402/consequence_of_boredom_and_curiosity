#ifndef COB_GEMM_H
#define COB_GEMM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * All multiply functions overwrite C (m x n) with A (m x k) times B (k x n).
 * Matrices use row-major storage. Row strides count floats and must satisfy
 * lda >= k, ldb >= n and ldc >= n. C needs no initialization and its padding
 * is untouched. If m <= 0, n <= 0 or k <= 0, the call leaves C unchanged.
 *
 * Provide valid buffers and keep C separate from both inputs, including
 * packed storage. Dimensions, element offsets and rounded panel dimensions
 * must fit in int. Byte counts must fit in size_t. Multiply calls return no
 * status and do not check every precondition.
 *
 * Results are FP32. Accumulation order and rounding can vary with the inputs,
 * shape and kernel. There is no universal absolute error bound or guarantee
 * of bitwise agreement with the reference.
 */

/* Default tile sizes. The packed layout depends on the library build. */
enum {
    COB_SGEMM_MR = 8,
    COB_SGEMM_NR = 8
};

/*
 * Each packed descriptor owns a copy of its input. The source can be
 * changed or freed after packing. Treat the fields and data as read-only.
 * Reuse the descriptor by pointer and avoid shallow copies.
 */
typedef struct cob_packed_b_f32 {
    int k;
    int n;
    int nr;
    size_t bytes;
    float* data;
} cob_packed_b_f32;

typedef struct cob_packed_a_f32 {
    int m;
    int k;
    int mr;
    size_t bytes;
    float* data;
} cob_packed_a_f32;

/* Scalar reference with a float accumulator. The caller must check strides. */
void cob_sgemm_ref_rowmajor(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc);

/*
 * Both packers return 0 on success or -1 for a null pointer, nonpositive
 * dimension, short row stride or allocation failure. On failure a non-null
 * output descriptor is empty.
 *
 * Pass a fresh descriptor or release it first with the matching free
 * function. Packing overwrites the descriptor even on failure, so packing
 * twice without freeing leaks the first allocation. Both free functions
 * accept NULL and reset a valid or zero-initialized descriptor to empty.
 */
int cob_sgemm_pack_b(
    cob_packed_b_f32* packed,
    int k,
    int n,
    const float* b,
    int ldb);

void cob_sgemm_free_packed_b(cob_packed_b_f32* packed);

int cob_sgemm_pack_a(
    cob_packed_a_f32* packed,
    int m,
    int k,
    const float* a,
    int lda);

void cob_sgemm_free_packed_a(cob_packed_a_f32* packed);

/*
 * Use the first n columns of packed B with unpacked A.
 * Requires n <= packed_b->n and k == packed_b->k.
 */
void cob_sgemm_rowmajor_packed_b(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc);

/*
 * Use the first m rows of packed A and first n columns of packed B.
 * Requires m <= packed_a->m and n <= packed_b->n. Both operands must
 * have been packed with the requested k.
 */
void cob_sgemm_rowmajor_packed_ab(
    int m,
    int n,
    int k,
    const cob_packed_a_f32* packed_a,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc);

/* Multiply two unpacked matrices. The library manages temporary storage. */
void cob_sgemm_rowmajor(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc);

#ifdef __cplusplus
}
#endif

#endif
