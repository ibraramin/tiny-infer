//! Incremental key/value cache for autoregressive decoding.
//!
//! Layout per token is `[n_heads, head_dim]` for K and V, appended in token order.
#![forbid(unsafe_code)]

pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    pub n_heads: usize,
    pub head_dim: usize,
    seq_len: usize,
}

impl KvCache {
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        assert!(n_heads > 0 && head_dim > 0);
        Self {
            k: Vec::new(),
            v: Vec::new(),
            n_heads,
            head_dim,
            seq_len: 0,
        }
    }

    /// Number of cached tokens.
    pub fn len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Append one token's K and V tensors, each shaped `[n_heads, head_dim]`.
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        let expected = self.n_heads * self.head_dim;
        assert_eq!(k.len(), expected, "k must be [n_heads, head_dim]");
        assert_eq!(v.len(), expected, "v must be [n_heads, head_dim]");
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        self.seq_len += 1;
    }

    /// All cached keys, shaped `[seq_len, n_heads, head_dim]`.
    pub fn k(&self) -> &[f32] {
        &self.k
    }

    /// All cached values, shaped `[seq_len, n_heads, head_dim]`.
    pub fn v(&self) -> &[f32] {
        &self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_append_equals_concatenated_full_tensor() {
        let mut cache = KvCache::new(2, 2);
        assert!(cache.is_empty());
        cache.append(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
        cache.append(&[9.0, 10.0, 11.0, 12.0], &[13.0, 14.0, 15.0, 16.0]);

        assert_eq!(cache.len(), 2);
        assert_eq!(
            cache.k(),
            &[1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0]
        );
        assert_eq!(
            cache.v(),
            &[5.0, 6.0, 7.0, 8.0, 13.0, 14.0, 15.0, 16.0]
        );
    }

    #[test]
    fn appends_reject_wrong_shapes() {
        let mut cache = KvCache::new(1, 2);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.append(&[1.0], &[2.0, 3.0]);
        }));
        assert!(result.is_err());
        assert_eq!(cache.len(), 0);
    }
}
