//! Dense Qwen2.5 decoder (burst 2).
//!
//! Weights are supplied already-dequantized as `f32` through [`TensorSource`], so this
//! module is architecture-agnostic with respect to the on-disk quantization. Every linear
//! layer uses [`matvec_transposed`] because GGUF stores weights as `[out_features,
//! in_features]`; rotary embedding uses the split-half convention (see [`rope_half`]).

#![forbid(unsafe_code)]

use crate::kv_cache::KvCache;
use crate::ops::{rms_norm, softmax, swiglu};
use crate::sampling::{sample, Rng};

/// Uniform, shape-checked access to dequantized weight tensors keyed by GGUF name.
pub trait TensorSource {
    /// Return the `f32` weights for `name` laid out row-major as `expected`.
    fn get(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, String>;
}

/// Adapter that turns a borrowed GGUF into the decoder's `[out, in]` convention.
///
/// GGUF stores tensor dims in **ggml order**: `dims[0]` is `ne[0]`, the fastest
/// (contiguous) dimension, and `dims[1]` is `ne[1]`, the row count. So a Qwen2.5
/// `blk.0.attn_k.weight = [896, 128]` is a 128-row × 896-column matrix, i.e. exactly
/// the decoder's `[out=128, in=896]` layout; `token_embd.weight = [896, 151936]` is
/// `[vocab=151936, dim=896]`. The flat dequantized bytes are therefore already in
/// the right order — only the *interpretation* of the dim pair was wrong in burst 2
/// (it swapped vocab and dim in `Config::from_gguf`). This adapter validates the ggml
/// dim order and passes the flat data through unchanged.
pub struct GgufTensorSource<'a> {
    pub g: &'a crate::gguf::Gguf<'a>,
}

impl TensorSource for GgufTensorSource<'_> {
    fn get(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
        let tensor = self
            .g
            .tensor(name)
            .ok_or_else(|| format!("missing tensor '{name}' in GGUF"))?;
        let dims = tensor.dims();
        if dims.len() != expected.len() {
            return Err(format!(
                "tensor '{name}': expected {} dimensions, found {}",
                expected.len(),
                dims.len()
            ));
        }
        let found = dims.iter().try_fold(1usize, |acc, &dim| {
            let dim = usize::try_from(dim)
                .map_err(|_| format!("tensor '{name}' has a dimension that overflows usize"))?;
            acc.checked_mul(dim)
                .ok_or_else(|| format!("tensor '{name}' element count overflows usize"))
        })?;
        let want = expected.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| format!("expected shape for '{name}' overflows usize"))
        })?;
        if found != want {
            return Err(format!(
                "tensor '{name}': expected {want} elements, GGUF has {found}"
            ));
        }
        // GGUF dims are [ne0, ne1] = [fast/contiguous, slow/rows]. For an
        // `[out, in]` matrix the engine expects, dims must read `[in, out]`.
        if expected.len() == 2 {
            let fast = usize::try_from(dims[0]).map_err(|_| "dimension overflows usize")?;
            let rows = usize::try_from(dims[1]).map_err(|_| "dimension overflows usize")?;
            let (out, inn) = (expected[0], expected[1]);
            if fast != inn || rows != out {
                return Err(format!(
                    "tensor '{name}': GGUF dims [{fast}, {rows}] do not match [in={inn}, out={out}]"
                ));
            }
        }
        tensor.dequantize()
    }
}

/// Decoder hyperparameters, either read from GGUF metadata or supplied by a caller.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

/// Accept either `Option<T>` or `Result<T, E>` from the GGUF metadata getters.
///
/// The GGUF writer and this module are landed by different hands; tolerating both
/// conventional return types keeps `from_gguf` coupled only to the method names.
trait MetaValue<T> {
    fn required(self, key: &str) -> Result<T, String>;
}

impl<T> MetaValue<T> for Option<T> {
    fn required(self, key: &str) -> Result<T, String> {
        self.ok_or_else(|| format!("missing GGUF metadata key `{key}`"))
    }
}

impl<T, E: std::fmt::Display> MetaValue<T> for Result<T, E> {
    fn required(self, key: &str) -> Result<T, String> {
        self.map_err(|e| format!("GGUF metadata key `{key}`: {e}"))
    }
}

/// Read an integer metadata field, accepting either the u32 or u64 GGUF representation.
fn meta_usize(g: &crate::gguf::Gguf<'_>, key: &str) -> Result<usize, String> {
    if let Ok(v) = g.metadata_u32(key).required(key) {
        return usize::try_from(v).map_err(|_| format!("{key} does not fit in usize"));
    }
    if let Ok(v) = g.metadata_u64(key).required(key) {
        return usize::try_from(v).map_err(|_| format!("{key} does not fit in usize"));
    }
    Err(format!(
        "GGUF metadata key `{key}` is missing or is neither u32 nor u64"
    ))
}

fn meta_f32(g: &crate::gguf::Gguf<'_>, key: &str) -> Result<f32, String> {
    g.metadata_f32(key).required(key)
}

impl Config {
    /// Reject zero, non-divisible, or otherwise inconsistent dimensions.
    ///
    /// Kept separate from [`Config::from_gguf`] so the validation logic is testable
    /// without constructing a `Gguf` value.
    fn validate(&self) -> Result<(), String> {
        let nonzero = |name: &str, v: usize| -> Result<(), String> {
            if v == 0 {
                Err(format!("{name} must be > 0"))
            } else {
                Ok(())
            }
        };
        nonzero("dim", self.dim)?;
        nonzero("hidden_dim", self.hidden_dim)?;
        nonzero("n_layers", self.n_layers)?;
        nonzero("n_heads", self.n_heads)?;
        nonzero("n_kv_heads", self.n_kv_heads)?;
        nonzero("head_dim", self.head_dim)?;
        nonzero("vocab_size", self.vocab_size)?;

        if self.dim % self.n_heads != 0 {
            return Err(format!(
                "dim {} is not divisible by n_heads {}",
                self.dim, self.n_heads
            ));
        }
        if self.n_kv_heads > self.n_heads {
            return Err(format!(
                "n_kv_heads {} exceeds n_heads {}",
                self.n_kv_heads, self.n_heads
            ));
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err(format!(
                "n_heads {} is not divisible by n_kv_heads {}",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.head_dim != self.dim / self.n_heads {
            return Err(format!(
                "head_dim {} disagrees with dim / n_heads = {}",
                self.head_dim,
                self.dim / self.n_heads
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("rope_theta must be finite and positive: {}", self.rope_theta));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(format!("norm_eps must be finite and positive: {}", self.norm_eps));
        }
        Ok(())
    }

    /// Read Qwen2.5 hyperparameters from GGUF metadata and the embedding tensor shape.
    pub fn from_gguf(g: &crate::gguf::Gguf<'_>) -> Result<Self, String> {
        let n_layers = meta_usize(g, "qwen2.block_count")?;
        let dim = meta_usize(g, "qwen2.embedding_length")?;
        let hidden_dim = meta_usize(g, "qwen2.feed_forward_length")?;
        let n_heads = meta_usize(g, "qwen2.attention.head_count")?;
        // llama.cpp treats a missing head_count_kv as multi-head attention.
        let n_kv_heads = match meta_usize(g, "qwen2.attention.head_count_kv") {
            Ok(v) => v,
            Err(_) => n_heads,
        };
        let rope_theta = meta_f32(g, "qwen2.rope.freq_base")?;
        let norm_eps = meta_f32(g, "qwen2.attention.layer_norm_rms_epsilon")?;

        let emb = g
            .tensor("token_embd.weight")
            .ok_or_else(|| "missing GGUF tensor `token_embd.weight`".to_string())?;
        let dims = emb.dims();
        if dims.len() != 2 {
            return Err(format!(
                "token_embd.weight must be 2-D [dim, vocab] (GGUF layout), got {dims:?}"
            ));
        }
        // GGUF v3 stores the token embedding as [dim, vocab], not [vocab, dim].
        let emb_in = usize::try_from(dims[0])
            .map_err(|_| "token_embd.weight feature dimension overflows usize".to_string())?;
        let vocab_size = usize::try_from(dims[1])
            .map_err(|_| "token_embd.weight vocab dimension overflows usize".to_string())?;
        if emb_in != dim {
            return Err(format!(
                "token_embd.weight dims {:?} disagree with qwen2.embedding_length {dim} \
                 (GGUF layout is [dim, vocab])",
                dims
            ));
        }
        let head_dim = dim
            .checked_div(n_heads)
            .filter(|d| *d != 0)
            .ok_or_else(|| {
                "qwen2.embedding_length must be non-zero and divisible by head_count".to_string()
            })?;

        let cfg = Self {
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            rope_theta,
            norm_eps,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Weight matrices for one decoder block, all stored as `[out, in]` row-major `f32`.
struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    // Qwen2.5 uses QKV biases; absent in some checkpoints, so optional here.
    attn_q_bias: Option<Vec<f32>>,
    attn_k_bias: Option<Vec<f32>>,
    attn_v_bias: Option<Vec<f32>>,
    attn_output: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

/// A dense Qwen2.5 decoder with per-layer KV caches supplied by the caller.
pub struct Model {
    cfg: Config,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    output: Vec<f32>,
    layers: Vec<LayerWeights>,
}

/// Multiply a GGUF-style `[out, in]` weight matrix by an `[in]` vector.
///
/// GGUF stores linear weights as `[out_features, in_features]`. Calling `ops::matmul`
/// with such a matrix would compute `W * x` for a *column* layout and give wrong results;
/// the correct row-major contraction is `y[i] = sum_j w[i * in + j] * x[j]`.
fn matvec_transposed(w: &[f32], x: &[f32]) -> Vec<f32> {
    // Burst 2 wires the SIMD kernel into every linear layer; `simd_backend()`
    // reports whether that kernel is AVX2/FMA or the portable scalar fallback.
    crate::simd::matvec_transposed_simd(w, x)
}

/// In-place rotary embedding using llama.cpp / Qwen2.5 SPLIT-HALF pairs.
///
/// For head `h`, element `i` is rotated with element `i + head_dim / 2`, with inverse
/// frequency `1 / theta^(2i / head_dim)`. The burst-1 `ops::rope` helper instead pairs
/// ADJACENT elements `(2i, 2i + 1)`. Both are valid RoPE variants but they are NOT
/// interchangeable; Qwen2.5 checkpoints require this split-half form for parity.
fn rope_half(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    assert_eq!(x.len(), n_heads * head_dim, "x must be [n_heads, head_dim]");
    assert_eq!(head_dim % 2, 0, "head_dim must be even for split-half RoPE");
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (c, s) = (angle.cos(), angle.sin());
            let a = x[base + i];
            let b = x[base + i + half];
            x[base + i] = a * c - b * s;
            x[base + i + half] = a * s + b * c;
        }
    }
}

fn checked_len(expected: &[usize]) -> Result<usize, String> {
    expected
        .iter()
        .try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| "tensor shape overflows usize".to_string())
        })
}

fn load(src: &dyn TensorSource, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
    let w = src
        .get(name, expected)
        .map_err(|e| format!("tensor `{name}`: {e}"))?;
    let want = checked_len(expected)?;
    if w.len() != want {
        return Err(format!(
            "tensor `{name}`: expected {want} floats, got {}",
            w.len()
        ));
    }
    Ok(w)
}

impl Model {
    /// Build a decoder by pulling every named tensor from `src` in dequantized form.
    pub fn from_source(src: &dyn TensorSource, cfg: Config) -> Result<Self, String> {
        cfg.validate()?;
        let c = &cfg;
        let qw = c
            .n_heads
            .checked_mul(c.head_dim)
            .ok_or_else(|| "n_heads * head_dim overflows usize".to_string())?;
        let kvw = c
            .n_kv_heads
            .checked_mul(c.head_dim)
            .ok_or_else(|| "n_kv_heads * head_dim overflows usize".to_string())?;

        let token_embd = load(src, "token_embd.weight", &[c.vocab_size, c.dim])?;
        let output_norm = load(src, "output_norm.weight", &[c.dim])?;
        // `get` cannot distinguish "absent" from "wrong shape"; either way tying the
        // output head to the embedding is the safe llama.cpp-compatible fallback.
        let output = match load(src, "output.weight", &[c.vocab_size, c.dim]) {
            Ok(w) => w,
            Err(_) => token_embd.clone(),
        };

        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let p = format!("blk.{i}.");
            layers.push(LayerWeights {
                attn_norm: load(src, &format!("{p}attn_norm.weight"), &[c.dim])?,
                attn_q: load(src, &format!("{p}attn_q.weight"), &[qw, c.dim])?,
                attn_k: load(src, &format!("{p}attn_k.weight"), &[kvw, c.dim])?,
                attn_v: load(src, &format!("{p}attn_v.weight"), &[kvw, c.dim])?,
                attn_q_bias: load(src, &format!("{p}attn_q.bias"), &[qw]).ok(),
                attn_k_bias: load(src, &format!("{p}attn_k.bias"), &[kvw]).ok(),
                attn_v_bias: load(src, &format!("{p}attn_v.bias"), &[kvw]).ok(),
                attn_output: load(src, &format!("{p}attn_output.weight"), &[c.dim, qw])?,
                ffn_norm: load(src, &format!("{p}ffn_norm.weight"), &[c.dim])?,
                ffn_gate: load(src, &format!("{p}ffn_gate.weight"), &[c.hidden_dim, c.dim])?,
                ffn_up: load(src, &format!("{p}ffn_up.weight"), &[c.hidden_dim, c.dim])?,
                ffn_down: load(src, &format!("{p}ffn_down.weight"), &[c.dim, c.hidden_dim])?,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Process a single token at absolute position `pos`, updating all layer caches.
    /// Returns logits of length `vocab_size`.
    pub fn forward(&self, token: u32, pos: usize, caches: &mut [KvCache]) -> Vec<f32> {
        let c = &self.cfg;
        assert_eq!(caches.len(), c.n_layers, "one KV cache per layer");
        let tok = token as usize;
        assert!(tok < c.vocab_size, "token id {token} out of range");
        let mut x = self.token_embd[tok * c.dim..(tok + 1) * c.dim].to_vec();

        for (li, layer) in self.layers.iter().enumerate() {
            // --- grouped-query self-attention with pre-norm residual ---
            let xn = rms_norm(&x, Some(&layer.attn_norm), c.norm_eps);
            let mut q = matvec_transposed(&layer.attn_q, &xn);
            let mut k = matvec_transposed(&layer.attn_k, &xn);
            let mut v = matvec_transposed(&layer.attn_v, &xn);
            if let Some(b) = &layer.attn_q_bias {
                for (xv, bv) in q.iter_mut().zip(b) {
                    *xv += bv;
                }
            }
            if let Some(b) = &layer.attn_k_bias {
                for (xv, bv) in k.iter_mut().zip(b) {
                    *xv += bv;
                }
            }
            if let Some(b) = &layer.attn_v_bias {
                for (xv, bv) in v.iter_mut().zip(b) {
                    *xv += bv;
                }
            }
            rope_half(&mut q, c.n_heads, c.head_dim, pos, c.rope_theta);
            rope_half(&mut k, c.n_kv_heads, c.head_dim, pos, c.rope_theta);

            let cache = &mut caches[li];
            cache.append(&k, &v);
            let seq = cache.len();
            let scale = 1.0 / (c.head_dim as f32).sqrt();
            let kv_mul = c.n_heads / c.n_kv_heads;
            let mut attn = vec![0.0f32; q.len()];

            for h in 0..c.n_heads {
                let kv_head = h / kv_mul;
                let qoff = h * c.head_dim;
                let mut scores = Vec::with_capacity(seq);
                for t in 0..seq {
                    let koff = (t * c.n_kv_heads + kv_head) * c.head_dim;
                    let mut dot = 0.0f32;
                    for i in 0..c.head_dim {
                        dot += q[qoff + i] * cache.k()[koff + i];
                    }
                    scores.push(dot * scale);
                }
                let probs = softmax(&scores);
                for i in 0..c.head_dim {
                    let mut acc = 0.0f32;
                    for t in 0..seq {
                        let voff = (t * c.n_kv_heads + kv_head) * c.head_dim;
                        acc += probs[t] * cache.v()[voff + i];
                    }
                    attn[qoff + i] = acc;
                }
            }
            let attn_out = matvec_transposed(&layer.attn_output, &attn);
            for (xv, dv) in x.iter_mut().zip(attn_out) {
                *xv += dv;
            }

            // --- SwiGLU feed-forward with pre-norm residual ---
            let xn2 = rms_norm(&x, Some(&layer.ffn_norm), c.norm_eps);
            let gate = matvec_transposed(&layer.ffn_gate, &xn2);
            let up = matvec_transposed(&layer.ffn_up, &xn2);
            let act = swiglu(&gate, &up);
            let down = matvec_transposed(&layer.ffn_down, &act);
            for (xv, dv) in x.iter_mut().zip(down) {
                *xv += dv;
            }
        }

        let xn = rms_norm(&x, Some(&self.output_norm), c.norm_eps);
        matvec_transposed(&self.output, &xn)
    }

    /// Process all prompt tokens in order; return the logits after the final token.
    pub fn prefill(&self, tokens: &[u32], caches: &mut [KvCache]) -> Vec<f32> {
        let mut logits = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            logits = self.forward(token, pos, caches);
        }
        logits
    }

    /// Prefill once, then sample and decode `max_new` tokens; returns prompt + new tokens.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Vec<u32> {
        let mut out = prompt.to_vec();
        let mut caches: Vec<KvCache> = (0..self.cfg.n_layers)
            .map(|_| KvCache::new(self.cfg.n_kv_heads, self.cfg.head_dim))
            .collect();
        let mut rng = Rng::new(seed);

        let mut pos;
        let mut logits = if prompt.is_empty() {
            // No BOS id is available through this API; use token 0 as an implicit BOS
            // so an empty prompt still yields valid logits instead of an empty slice.
            pos = 1;
            self.forward(0, 0, &mut caches)
        } else {
            pos = prompt.len();
            self.prefill(prompt, &mut caches)
        };

        for _ in 0..max_new {
            let next = sample(&logits, temperature, top_p, &mut rng) as u32;
            out.push(next);
            logits = self.forward(next, pos, &mut caches);
            pos += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct HashMapSource {
        tensors: HashMap<String, Vec<f32>>,
    }

    impl TensorSource for HashMapSource {
        fn get(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, String> {
            match self.tensors.get(name) {
                None => Err(format!("missing tensor `{name}`")),
                Some(v) => {
                    let want: usize = expected.iter().product();
                    if v.len() != want {
                        Err(format!(
                            "tensor `{name}`: expected {want} floats, got {}",
                            v.len()
                        ))
                    } else {
                        Ok(v.clone())
                    }
                }
            }
        }
    }

    /// Deterministic small weights in [-0.1, 0.1) so activations stay finite.
    fn tensor_for(name: &str, dims: &[usize]) -> Vec<f32> {
        let mut s: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            s = (s ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
        let len: usize = dims.iter().product();
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            out.push((u - 0.5) * 0.2);
        }
        out
    }

    fn tiny_cfg() -> Config {
        Config {
            dim: 8,
            hidden_dim: 16,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 2,
            vocab_size: 16,
            rope_theta: 100.0,
            norm_eps: 1e-5,
        }
    }

    fn tiny_source(with_output: bool) -> HashMapSource {
        let c = tiny_cfg();
        let mut tensors = HashMap::new();
        let mut add = |name: String, dims: &[usize]| {
            tensors.insert(name.clone(), tensor_for(&name, dims));
        };
        add("token_embd.weight".into(), &[c.vocab_size, c.dim]);
        add("output_norm.weight".into(), &[c.dim]);
        if with_output {
            add("output.weight".into(), &[c.vocab_size, c.dim]);
        }
        let q = c.n_heads * c.head_dim;
        let kv = c.n_kv_heads * c.head_dim;
        for i in 0..c.n_layers {
            let p = format!("blk.{i}.");
            add(format!("{p}attn_norm.weight"), &[c.dim]);
            add(format!("{p}attn_q.weight"), &[q, c.dim]);
            add(format!("{p}attn_k.weight"), &[kv, c.dim]);
            add(format!("{p}attn_v.weight"), &[kv, c.dim]);
            add(format!("{p}attn_output.weight"), &[c.dim, q]);
            add(format!("{p}ffn_norm.weight"), &[c.dim]);
            add(format!("{p}ffn_gate.weight"), &[c.hidden_dim, c.dim]);
            add(format!("{p}ffn_up.weight"), &[c.hidden_dim, c.dim]);
            add(format!("{p}ffn_down.weight"), &[c.dim, c.hidden_dim]);
        }
        HashMapSource { tensors }
    }

    fn fresh_caches(c: &Config) -> Vec<KvCache> {
        (0..c.n_layers)
            .map(|_| KvCache::new(c.n_kv_heads, c.head_dim))
            .collect()
    }

    #[test]
    fn matvec_transposed_matches_hand_math() {
        let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
        let x = [1.0f32, 2.0, 3.0];
        assert_eq!(matvec_transposed(&w, &x), vec![14.0, 32.0]);
        let w2: Vec<f32> = (1..=8).map(|v| v as f32).collect(); // [2, 4]
        assert_eq!(matvec_transposed(&w2, &[1.0; 4]), vec![10.0, 26.0]);
    }

    #[test]
    fn rope_half_is_identity_at_position_zero() {
        let mut x: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.13).collect();
        let before = x.clone();
        rope_half(&mut x, 2, 4, 0, 100.0);
        for (a, b) in x.iter().zip(&before) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_half_rotates_a_pair_by_expected_angle() {
        let mut x = [1.0f32, 0.0];
        rope_half(&mut x, 1, 2, 1, 10_000.0);
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6, "x={x:?}");
        assert!((x[1] - 1.0f32.sin()).abs() < 1e-6, "x={x:?}");
    }

    #[test]
    fn rope_half_uses_split_half_not_adjacent_pairs() {
        // head_dim=4: pair 0 is (0,2), pair 1 is (1,3) -- NOT (0,1) and (2,3).
        let mut x = [1.0f32, 0.0, 0.0, 0.0];
        rope_half(&mut x, 1, 4, 1, 100.0);
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6, "x={x:?}");
        assert!(x[1].abs() < 1e-6, "adjacent-pair RoPE would rotate x[1]");
        assert!((x[2] - 1.0f32.sin()).abs() < 1e-6, "x={x:?}");
        assert!(x[3].abs() < 1e-6);
    }

    #[test]
    fn forward_logits_are_vocab_sized_and_finite() {
        let c = tiny_cfg();
        let model = Model::from_source(&tiny_source(true), c).unwrap();
        let mut caches = fresh_caches(&model.cfg);
        let logits = model.forward(3, 0, &mut caches);
        assert_eq!(logits.len(), c.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(caches.iter().all(|cache| cache.len() == 1));
        assert_eq!(model.config().dim, c.dim);
    }

    #[test]
    fn prefill_matches_step_by_step_forward_and_grows_cache() {
        let c = tiny_cfg();
        let model = Model::from_source(&tiny_source(true), c).unwrap();
        let tokens = [1u32, 5, 9, 2];

        let mut c_prefill = fresh_caches(&model.cfg);
        let a = model.prefill(&tokens, &mut c_prefill);

        let mut c_step = fresh_caches(&model.cfg);
        let mut b = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            b = model.forward(t, pos, &mut c_step);
        }

        assert_eq!(a.len(), c.vocab_size);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-5, "logit {i}: {x} vs {y}");
        }
        for (ca, cb) in c_prefill.iter().zip(&c_step) {
            assert_eq!(ca.len(), tokens.len());
            assert_eq!(cb.len(), tokens.len());
            assert_eq!(ca.k(), cb.k());
            assert_eq!(ca.v(), cb.v());
        }
    }

    #[test]
    fn generate_is_seed_reproducible_and_includes_prompt() {
        let c = tiny_cfg();
        let model = Model::from_source(&tiny_source(false), c).unwrap();
        let prompt = [4u32, 7, 1];
        let a = model.generate(&prompt, 5, 0.8, 0.9, 123);
        let b = model.generate(&prompt, 5, 0.8, 0.9, 123);
        assert_eq!(a, b);
        assert_eq!(a.len(), prompt.len() + 5);
        assert_eq!(&a[..prompt.len()], &prompt);
        assert!(a.iter().all(|&t| (t as usize) < c.vocab_size));
        let zero_new = model.generate(&prompt, 0, 0.8, 0.9, 123);
        assert_eq!(zero_new, prompt);
    }

    #[test]
    fn tied_output_head_matches_explicit_output_weight() {
        let c = tiny_cfg();
        let mut explicit_src = tiny_source(true);
        let emb = explicit_src.tensors.get("token_embd.weight").unwrap().clone();
        explicit_src.tensors.insert("output.weight".into(), emb);

        let tied = Model::from_source(&tiny_source(false), c).unwrap();
        let explicit = Model::from_source(&explicit_src, c).unwrap();
        let mut c1 = fresh_caches(&tied.cfg);
        let mut c2 = fresh_caches(&explicit.cfg);
        assert_eq!(tied.forward(2, 0, &mut c1), explicit.forward(2, 0, &mut c2));
    }

    #[test]
    fn config_validation_rejects_inconsistent_dims() {
        assert!(tiny_cfg().validate().is_ok());

        let mut c = tiny_cfg();
        c.head_dim = 3; // dim / n_heads == 2
        assert!(c.validate().is_err());

        let mut c = tiny_cfg();
        c.dim = 7; // not divisible by 4 heads
        assert!(c.validate().is_err());

        let mut c = tiny_cfg();
        c.n_kv_heads = 3; // 4 % 3 != 0
        assert!(c.validate().is_err());

        let mut c = tiny_cfg();
        c.rope_theta = 0.0;
        assert!(c.validate().is_err());
    }

    #[test]
    fn from_source_rejects_bad_inputs_without_panicking() {
        let mut src = tiny_source(false);
        src.tensors.remove("token_embd.weight");
        assert!(Model::from_source(&src, tiny_cfg()).is_err());

        let src = tiny_source(false);
        let mut c = tiny_cfg();
        c.head_dim = 3;
        assert!(Model::from_source(&src, c).is_err());
    }

    // Minimal GGUF v3 image: 7 Qwen2.5 metadata entries and one F32
    // `token_embd.weight` tensor of shape [emb_in, 16] (GGUF's real [dim, vocab] layout).
    fn minimal_gguf(dim: u32, emb_in: u64) -> Vec<u8> {
        fn kv_u32(key: &str, v: u32, out: &mut Vec<u8>) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes()); // GGUF U32 type id
            out.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(key: &str, v: f32, out: &mut Vec<u8>) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&6u32.to_le_bytes()); // GGUF F32 type id
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // version 3
        b.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&7u64.to_le_bytes()); // kv_count
        kv_u32("qwen2.block_count", 2, &mut b);
        kv_u32("qwen2.embedding_length", dim, &mut b);
        kv_u32("qwen2.feed_forward_length", 16, &mut b);
        kv_u32("qwen2.attention.head_count", 4, &mut b);
        kv_u32("qwen2.attention.head_count_kv", 2, &mut b);
        kv_f32("qwen2.rope.freq_base", 100.0, &mut b);
        kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-5, &mut b);

        let name = "token_embd.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        b.extend_from_slice(&emb_in.to_le_bytes()); // dim (GGUF [dim, vocab])
        b.extend_from_slice(&16u64.to_le_bytes()); // vocab_size
        b.extend_from_slice(&0u32.to_le_bytes()); // GGUF F32 dtype
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor offset

        while b.len() % 32 != 0 {
            b.push(0); // DEFAULT_ALIGNMENT
        }
        b.resize(b.len() + 16 * emb_in as usize * 4, 0); // F32 payload
        b
    }

    #[test]
    fn config_from_gguf_reads_metadata_and_rejects_inconsistent_dims() {
        let good_bytes = minimal_gguf(8, 8);
        let good = crate::gguf::Gguf::parse(&good_bytes).unwrap();
        let cfg = Config::from_gguf(&good).unwrap();
        assert_eq!(cfg.dim, 8);
        assert_eq!(cfg.hidden_dim, 16);
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 2);
        assert_eq!(cfg.vocab_size, 16);
        assert!((cfg.rope_theta - 100.0).abs() < 1e-6);
        assert!((cfg.norm_eps - 1e-5).abs() < 1e-9);

        // Embedding tensor's in-features disagree with qwen2.embedding_length.
        let bad_bytes = minimal_gguf(8, 6);
        let bad = crate::gguf::Gguf::parse(&bad_bytes).unwrap();
        assert!(Config::from_gguf(&bad).is_err());

        // dim 7 is not divisible by head_count 4.
        let bad_bytes = minimal_gguf(7, 7);
        let bad = crate::gguf::Gguf::parse(&bad_bytes).unwrap();
        assert!(Config::from_gguf(&bad).is_err());
    }

    /// A GGUF whose embedding uses the OLD `[vocab, dim]` layout must be rejected.
    #[test]
    fn config_rejects_non_gguf_embedding_layout() {
        fn kv_u32(key: &str, v: u32, out: &mut Vec<u8>) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(key: &str, v: f32, out: &mut Vec<u8>) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&7u64.to_le_bytes());
        kv_u32("qwen2.block_count", 2, &mut b);
        kv_u32("qwen2.embedding_length", 8, &mut b);
        kv_u32("qwen2.feed_forward_length", 16, &mut b);
        kv_u32("qwen2.attention.head_count", 4, &mut b);
        kv_u32("qwen2.attention.head_count_kv", 2, &mut b);
        kv_f32("qwen2.rope.freq_base", 100.0, &mut b);
        kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-5, &mut b);
        let name = "token_embd.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&16u64.to_le_bytes()); // old [vocab, dim]
        b.extend_from_slice(&8u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.resize(b.len() + 16 * 8 * 4, 0);
        let g = crate::gguf::Gguf::parse(&b).unwrap();
        assert!(Config::from_gguf(&g).is_err(), "old [vocab, dim] layout must fail");
    }

    /// Discriminating test: GGUF dims are [ne0, ne1] ([fast, rows]). For an
    /// `[out=2, in=3]` matrix the GGUF dims must read [3, 2], and the flat bytes
    /// are returned unchanged (they are already row-major in the engine's view).
    #[test]
    fn gguf_tensor_source_respects_ggml_dim_order() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&0u64.to_le_bytes()); // metadata
        let name = "w";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes()); // ne0 = in = 3
        b.extend_from_slice(&2u64.to_le_bytes()); // ne1 = out = 2
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for v in 1..=6u32 {
            b.extend_from_slice(&(v as f32).to_le_bytes());
        }
        let g = crate::gguf::Gguf::parse(&b).unwrap();
        let src = super::GgufTensorSource { g: &g };
        let w = src.get("w", &[2, 3]).expect("ggml dim order must be accepted");
        // GGUF rows of ne0=3: [1,2,3] [4,5,6] — flat order is preserved.
        assert_eq!(w, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(src.get("w", &[3, 2]).is_err(), "wrong shape must fail loudly");
    }
}
