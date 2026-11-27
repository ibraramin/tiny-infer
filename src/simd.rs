//! CPU SIMD matmul with runtime feature detection and a safe scalar fallback.
//!
//! Semantics mirror `crate::ops::matmul`: `a` is row-major `[m, k]`, `b` is
//! row-major `[k, n]`, and the result is row-major `[m, n]`.

// The crate root denies `unsafe_code`. The AVX2/FMA kernels below need architecture
// intrinsics, so this module opts back in *narrowly*: every `unsafe` block here is
// either an intrinsic call or a call to a `#[target_feature]` kernel whose CPU
// features have just been verified at runtime. No other module relaxes the lint.
#![allow(unsafe_code)]

/// Row-major matrix multiply with SIMD when the running CPU supports it.
///
/// `a` is `m x k`, `b` is `k x n`, result is `m x n`. Length assertions and
/// accumulation order match [`crate::ops::matmul`]; columns beyond an AVX2
/// vector width are finished with the same scalar loop.
pub fn matmul_simd(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "a must have m*k elements");
    assert_eq!(b.len(), k * n, "b must have k*n elements");

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the runtime probe proves the executing CPU has the target
            // features enabled on the kernel being called (avx2, plus fma in the
            // first branch). Slice lengths were asserted above, and the kernels
            // keep every vector load/store inside `b` and `c`.
            if std::is_x86_feature_detected!("fma") {
                return unsafe { matmul_avx2_fma(a, b, m, k, n) };
            }
            return unsafe { matmul_avx2(a, b, m, k, n) };
        }
    }

    // aarch64 (NEON is intentionally not wired up here) and every other target
    // take the portable scalar path; see `simd_backend`.
    matmul_scalar(a, b, m, k, n)
}

/// Vector-by-GGUF-weight contraction used by the decoder's linear layers.
///
/// `w` is `[out, in]` row-major (the GGUF layout) and `x` is `[in]`, so
/// `y[i] = sum_j w[i*in + j] * x[j]`. This is the SIMD analogue of the model's
/// scalar reference; SIMD is applied across the input dimension `in`.
pub fn matvec_transposed_simd(w: &[f32], x: &[f32]) -> Vec<f32> {
    let inn = x.len();
    assert!(inn > 0 && w.len() % inn == 0, "w must be [out, in] row-major");

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature detection guarantees AVX2 (and FMA in the
            // first branch); all vector loads below are bounded by `inn`/`w.len()`.
            if std::is_x86_feature_detected!("fma") {
                return unsafe { matvec_avx2_fma(w, x) };
            }
            return unsafe { matvec_avx2(w, x) };
        }
    }
    matvec_scalar(w, x)
}

fn matvec_scalar(w: &[f32], x: &[f32]) -> Vec<f32> {
    let inn = x.len();
    w.chunks_exact(inn)
        .map(|row| row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>())
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_avx2_fma(w: &[f32], x: &[f32]) -> Vec<f32> {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    const LANES: usize = 8;
    let inn = x.len();
    let mut y = Vec::with_capacity(w.len() / inn);
    for row in w.chunks_exact(inn) {
        let mut acc = _mm256_setzero_ps();
        let mut j = 0;
        // SAFETY: `j + 8 <= inn` bounds both the `w` row load and the `x` load.
        unsafe {
            while j + LANES <= inn {
                let wv = _mm256_loadu_ps(row.as_ptr().add(j));
                let xv = _mm256_loadu_ps(x.as_ptr().add(j));
                acc = _mm256_fmadd_ps(wv, xv, acc);
                j += LANES;
            }
        }
        let mut lanes = [0.0f32; LANES];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        while j < inn {
            sum += row[j] * x[j];
            j += 1;
        }
        y.push(sum);
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_avx2(w: &[f32], x: &[f32]) -> Vec<f32> {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    const LANES: usize = 8;
    let inn = x.len();
    let mut y = Vec::with_capacity(w.len() / inn);
    for row in w.chunks_exact(inn) {
        let mut acc = _mm256_setzero_ps();
        let mut j = 0;
        // SAFETY: `j + 8 <= inn` bounds both the `w` row load and the `x` load.
        unsafe {
            while j + LANES <= inn {
                let wv = _mm256_loadu_ps(row.as_ptr().add(j));
                let xv = _mm256_loadu_ps(x.as_ptr().add(j));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(wv, xv));
                j += LANES;
            }
        }
        let mut lanes = [0.0f32; LANES];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        while j < inn {
            sum += row[j] * x[j];
            j += 1;
        }
        y.push(sum);
    }
    y
}

/// Name of the kernel `matmul_simd` will use on this machine.
///
/// `"avx2"` on x86_64 with runtime AVX2 detection (FMA is used inside that
/// kernel when detected too, but the reported backend stays `"avx2"`),
/// otherwise `"scalar"`. The returned string is always non-empty and static.
pub fn simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    "scalar"
}

/// Portable reference loop: identical accumulation order to `ops::matmul`,
/// including skipping zero entries of `a`.
fn matmul_scalar(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        let arow = i * k;
        let crow = i * n;
        for p in 0..k {
            let av = a[arow + p];
            if av == 0.0 {
                continue;
            }
            let brow = p * n;
            for j in 0..n {
                c[crow + j] += av * b[brow + j];
            }
        }
    }
    c
}

/// AVX2 + FMA kernel. Called only after both features are detected at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmul_avx2_fma(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    const LANES: usize = 8;
    let mut c = vec![0.0f32; m * n];
    let bptr = b.as_ptr();
    let cptr = c.as_mut_ptr();

    for i in 0..m {
        let arow = i * k;
        let crow = i * n;
        let mut j = 0;
        while j + LANES <= n {
            // SAFETY: `j + 8 <= n`, so `[p*n + j .. p*n + j + 8)` lies inside row
            // `p` of `b` for every `p < k`, and `[crow + j .. crow + j + 8)`
            // lies inside row `i` of `c`. Lengths were asserted by the caller;
            // unaligned loads/stores are exactly what the `u` intrinsics allow.
            unsafe {
                let mut acc = _mm256_setzero_ps();
                for p in 0..k {
                    let av = a[arow + p];
                    if av == 0.0 {
                        continue;
                    }
                    let avx = _mm256_set1_ps(av);
                    let bv = _mm256_loadu_ps(bptr.add(p * n + j));
                    acc = _mm256_fmadd_ps(avx, bv, acc);
                }
                _mm256_storeu_ps(cptr.add(crow + j), acc);
            }
            j += LANES;
        }
        while j < n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[arow + p] * b[p * n + j];
            }
            *cptr.add(crow + j) = sum;
            j += 1;
        }
    }
    c
}

/// AVX2 kernel without FMA (for CPUs with AVX2 but no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matmul_avx2(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    const LANES: usize = 8;
    let mut c = vec![0.0f32; m * n];
    let bptr = b.as_ptr();
    let cptr = c.as_mut_ptr();

    for i in 0..m {
        let arow = i * k;
        let crow = i * n;
        let mut j = 0;
        while j + LANES <= n {
            // SAFETY: same bounds as the FMA kernel: `j + 8 <= n` keeps both
            // the `b` row load and the `c` row store within their allocations.
            unsafe {
                let mut acc = _mm256_setzero_ps();
                for p in 0..k {
                    let av = a[arow + p];
                    if av == 0.0 {
                        continue;
                    }
                    let avx = _mm256_set1_ps(av);
                    let bv = _mm256_loadu_ps(bptr.add(p * n + j));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(avx, bv));
                }
                _mm256_storeu_ps(cptr.add(crow + j), acc);
            }
            j += LANES;
        }
        while j < n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[arow + p] * b[p * n + j];
            }
            *cptr.add(crow + j) = sum;
            j += 1;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny LCG (no rand crate): yields deterministic values in `[-1, 1)`.
    fn next(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*seed >> 32) & 0xffff) as f32 / 32768.0) - 1.0
    }

    #[test]
    fn one_by_one_and_two_by_two_are_exact() {
        assert_eq!(matmul_simd(&[3.0], &[4.0], 1, 1, 1), vec![12.0f32]);
        assert_eq!(
            matmul_simd(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2),
            vec![19.0f32, 22.0, 43.0, 50.0]
        );
    }

    #[test]
    fn sixteen_by_sixteen_matches_ops_within_tolerance() {
        let (m, k, n) = (16usize, 16usize, 16usize);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let a: Vec<f32> = (0..m * k).map(|_| next(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| next(&mut seed)).collect();
        let got = matmul_simd(&a, &b, m, k, n);
        let expected = crate::ops::matmul(&a, &b, m, k, n);
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max absolute difference = {max_diff}");
    }

    #[test]
    fn matvec_transposed_simd_matches_scalar_reference() {
        let (out, inn) = (9usize, 13usize);
        let mut seed = 0x0bad_c0de_1234_5678u64;
        let w: Vec<f32> = (0..out * inn).map(|_| next(&mut seed)).collect();
        let x: Vec<f32> = (0..inn).map(|_| next(&mut seed)).collect();
        let got = matvec_transposed_simd(&w, &x);
        let expected = matvec_scalar(&w, &x);
        assert_eq!(got.len(), out);
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "row {i}: {a} vs {b}");
        }
    }

    #[test]
    fn backend_name_is_non_empty() {
        assert!(!simd_backend().is_empty());
    }

    #[test]
    fn zero_matrices_produce_zeros() {
        let (m, k, n) = (3usize, 4usize, 5usize);
        let a = vec![0.0f32; m * k];
        let b = vec![0.0f32; k * n];
        let got = matmul_simd(&a, &b, m, k, n);
        assert!(got.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn scalar_tail_matches_ops() {
        // n = 3 and n = 11 both leave columns past the 8-wide vector loop.
        for n in [3usize, 11] {
            let (m, k) = (5usize, 7usize);
            let mut seed = 0xfeed_face_cafe_beefu64;
            let a: Vec<f32> = (0..m * k).map(|_| next(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| next(&mut seed)).collect();
            let got = matmul_simd(&a, &b, m, k, n);
            let expected = crate::ops::matmul(&a, &b, m, k, n);
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "n={n}, max absolute difference = {max_diff}");
        }
    }
}
