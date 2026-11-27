//! Seeded temperature + nucleus (top-p) sampling, dependency-free.
#![forbid(unsafe_code)]

use crate::ops::softmax;

/// Small deterministic xorshift64* generator: reproducible tests and demos.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)` using the top 24 bits of the generator output.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Sample a token index from logits using temperature and nucleus (top-p) truncation.
pub fn sample(logits: &[f32], temperature: f32, top_p: f32, rng: &mut Rng) -> usize {
    assert!(!logits.is_empty(), "logits must not be empty");
    assert!(temperature > 0.0, "temperature must be positive");
    assert!(
        (0.0..=1.0).contains(&top_p) && top_p > 0.0,
        "top_p must be in (0, 1]"
    );
    if logits.len() == 1 {
        return 0;
    }

    let scaled: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
    let probs = softmax(&scaled);

    let mut ranked: Vec<(f32, usize)> = probs.into_iter().zip(0..).collect();
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut cum = 0.0;
    let mut keep = 0;
    for (p, _) in &ranked {
        keep += 1;
        cum += p;
        if cum >= top_p {
            break;
        }
    }

    let r = rng.next_f32();
    let mut acc = 0.0;
    for (p, idx) in ranked.iter().take(keep) {
        acc += p / cum;
        if r < acc {
            return *idx;
        }
    }
    ranked[keep - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_zero_temperature_takes_argmax() {
        let mut rng = Rng::new(7);
        let idx = sample(&[0.0, 5.0, 1.0], 1e-9, 0.9, &mut rng);
        assert_eq!(idx, 1);
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let logits = [1.0, 2.0, 3.0, 4.0];
        let a = sample(&logits, 1.0, 1.0, &mut Rng::new(42));
        let b = sample(&logits, 1.0, 1.0, &mut Rng::new(42));
        assert_eq!(a, b);
    }

    #[test]
    fn top_p_one_keeps_all_candidates() {
        let mut rng = Rng::new(9);
        for _ in 0..100 {
            let idx = sample(&[0.5, 0.4, 0.3], 1.0, 1.0, &mut rng);
            assert!(idx < 3);
        }
    }

    #[test]
    fn small_top_p_excludes_low_probability_tokens() {
        // softmax([0, -0.5, -2]) ~= [0.574, 0.348, 0.078]; top_p=0.5 keeps only token 0.
        // A filter that kept all three would sample tokens 1 or 2 in ~43% of draws, so this
        // assertion genuinely falsifies a broken nucleus filter.
        let logits = [0.0, -0.5, -2.0];
        for seed in 0..256u64 {
            let idx = sample(&logits, 1.0, 0.5, &mut Rng::new(seed));
            assert_eq!(idx, 0, "seed {seed} sampled outside the nucleus");
        }
    }

    #[test]
    fn single_logit_is_returned_directly() {
        let mut rng = Rng::new(1);
        assert_eq!(sample(&[2.5], 0.7, 0.5, &mut rng), 0);
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        assert_eq!(a.next_u64(), b.next_u64());
        let mut rng = Rng::new(5);
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v));
        }
    }
}
