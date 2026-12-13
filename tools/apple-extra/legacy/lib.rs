//! Single-caller comparisons. The harness supplies disjoint, fully
//! initialized compact buffers, including C. No operand is retained.
use coral_aarch64::enums::CoralTranspose::NoTranspose;
use std::slice::{from_raw_parts, from_raw_parts_mut};
use tract_data::internal::{DatumType::F32, TensorView, TensorViewMut};
use tract_linalg::mmm::{AsInputValue, FusedSpec};

macro_rules! row_major {
    ($name:ident, |$m:ident, $n:ident, $k:ident, $a:ident, $b:ident, $c:ident| $body:block) => {
        #[no_mangle]
        unsafe extern "C" fn $name(
            m: i32, n: i32, k: i32, $a: *const f32, lda: i32, $b: *const f32, ldb: i32,
            $c: *mut f32, ldc: i32,
        ) {
            assert!(m > 0 && n > 0 && k > 0 && lda == k && ldb == n && ldc == n);
            let ($m, $n, $k) = (m as usize, n as usize, k as usize);
            $body
        }
    };
}

row_major!(mm, |m, n, k, a, b, c| {
    matrixmultiply::sgemm(m, k, n, 1., a, k as isize, 1, b, n as isize, 1, 0., c, n as isize, 1);
});

row_major!(coral, |m, n, k, a, b, c| {
    // The column-major view computes C^T = B^T A^T.
    coral_aarch64::level3::sgemm(NoTranspose, NoTranspose, n, m, k, 1., b, n, a, k, 0., c, n);
});

row_major!(rustgemm, |m, n, k, a, b, c| {
    // Column stride first. This interface computes alpha*C + beta*A*B.
    gemm::gemm(m, n, k, c, 1, n as isize, false, a, 1, k as isize, b, 1, n as isize,
               0., 1., false, false, false, gemm::Parallelism::None);
});

row_major!(tract, |m, n, k, a, b, c| {
    let mm = tract_linalg::MmmDispatch::native()
        .preferred_kernel(F32, Some(m), Some(k), Some(n)).unwrap();
    let (a_layout, b_layout) = &mm.packings()[0];
    let pa = a_layout.prepare_one_view(&TensorView::from_pod_bytes(
        F32, from_raw_parts(a.cast(), m*k*4), &[m, k], &[k as isize, 1]).unwrap(),
        1, 0).unwrap();
    let pb = b_layout.prepare_one_view(&TensorView::from_pod_bytes(
        F32, from_raw_parts(b.cast(), k*n*4), &[k, n], &[n as isize, 1]).unwrap(),
        0, 1).unwrap();
    let shape = [m, n];
    let strides = [n as isize, 1];
    let mut out = TensorViewMut::from_pod_bytes(
        F32, from_raw_parts_mut(c.cast(), m*n*4), &shape, &strides).unwrap();
    let dest = mm.c_view(Some(0), Some(1)).wrap(&mut out);
    mm.run(m, n, &[
        FusedSpec::AddMatMul {
            a: AsInputValue::Borrowed(&*pa),
            b: AsInputValue::Borrowed(&*pb),
            packing: 0,
        },
        FusedSpec::Store(dest),
    ]).unwrap();
});
