use blas_rust_sme::Sme;
use std::slice;
use std::sync::OnceLock;

static CPU: OnceLock<Sme> = OnceLock::new();

#[no_mangle]
pub extern "C" fn apple_rank_serial() -> i32 {
    CPU.get_or_init(|| Sme::detect().expect("SME unavailable"));
    1
}

/// # Safety
/// All buffers must cover the given dimensions in compact row-major
/// order. Output may not overlap the read-only input slices.
#[no_mangle]
pub unsafe extern "C" fn cob_sgemm_rowmajor(
    m: i32, n: i32, k: i32, a: *const f32, lda: i32, b: *const f32, ldb: i32, c: *mut f32, ldc: i32,
) {
    assert!(m > 0 && n > 0 && k > 0 && lda == k && ldb == n && ldc == n);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let mut scratch = vec![0.0f32; m * k];
    let a = unsafe { slice::from_raw_parts(a, m * k) };
    let b = unsafe { slice::from_raw_parts(b, k * n) };
    let c = unsafe { slice::from_raw_parts_mut(c, m * n) };
    CPU.get().unwrap().mul_into(m, n, k, a, b, c, &mut scratch).unwrap();
}
