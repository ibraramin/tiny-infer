//! Minimal, dependency-free numerical operators (row-major `f32`).

/// Row-major matrix multiply: `a` is `m x k`, `b` is `k x n`, result is `m x n`.
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "a must have m*k elements");
    assert_eq!(b.len(), k * n, "b must have k*n elements");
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

/// RMS normalization, optionally with a per-element gain.
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    assert!(!x.is_empty(), "rms_norm needs at least one element");
    assert!(weight.map_or(true, |w| w.len() == x.len()));
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| {
            let base = v * scale;
            match weight {
                Some(w) => base * w[i],
                None => base,
            }
        })
        .collect()
}

/// Numerically stable softmax over a non-empty slice.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    assert!(!x.is_empty(), "softmax needs at least one element");
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|v| v / sum).collect()
}

/// In-place rotary positional embedding over `[n_heads, head_dim]`, pairing elements `2i,2i+1`.
pub fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    assert_eq!(x.len(), n_heads * head_dim, "x must be [n_heads, head_dim]");
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    assert!(theta > 0.0);
    let half = head_dim / 2;
    for h in 0..n_heads {
        for i in 0..half {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (c, s) = (angle.cos(), angle.sin());
            let base = h * head_dim + 2 * i;
            let a = x[base];
            let b = x[base + 1];
            x[base] = a * c - b * s;
            x[base + 1] = a * s + b * c;
        }
    }
}

/// SwiGLU activation: `silu(a) * b`, elementwise.
pub fn swiglu(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&a, &b)| a / (1.0 + (-a).exp()) * b)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_hand_computation() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        assert_eq!(matmul(&a, &b, 2, 2, 2), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_with_identity_is_noop() {
        let a: Vec<f32> = (0..9).map(|v| v as f32).collect();
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(matmul(&a, &eye, 3, 3, 3), a);
    }

    #[test]
    fn rms_norm_unit_gain_has_unit_rms() {
        let out = rms_norm(&[1.0, 2.0, 3.0, 4.0], None, 1e-6);
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32).sqrt();
        assert!((rms - 1.0).abs() < 1e-6, "rms = {rms}");
    }

    #[test]
    fn softmax_is_stable_and_normalized() {
        let p = softmax(&[1000.0, 1001.0, 999.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(p[1] > p[0] && p[0] > p[2]);
    }

    #[test]
    fn rope_position_zero_is_identity() {
        let mut x = vec![0.25f32; 16];
        let before = x.clone();
        rope(&mut x, 2, 8, 0, 10000.0);
        for (a, b) in x.iter().zip(before.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_rotates_first_pair_by_one_radian() {
        let mut x = [1.0f32, 0.0];
        rope(&mut x, 1, 2, 1, 10_000.0);
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((x[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn rope_decays_frequency_across_head_dim() {
        // theta=10000, head_dim=8: per-pair inverse frequencies are 1, 0.1, 0.01, 0.001.
        let mut x = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        rope(&mut x, 1, 8, 3, 10_000.0);
        let expected_angles = [3.0f32, 0.3, 0.03, 0.003];
        for (pair, angle) in expected_angles.iter().enumerate() {
            assert!((x[2 * pair] - angle.cos()).abs() < 1e-6);
            assert!((x[2 * pair + 1] - angle.sin()).abs() < 1e-6);
        }
    }

    #[test]
    fn swiglu_matches_direct_formula() {
        let out = swiglu(&[1.0, -1.0], &[2.0, 3.0]);
        let expected = [
            1.0 / (1.0 + (-1.0f32).exp()) * 2.0,
            -1.0 / (1.0 + 1.0f32.exp()) * 3.0,
        ];
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
