//! Public-API smoke test for the burst-1 substrate.

use tiny_infer::{kv_cache::KvCache, ops, quant, sampling::Rng, VERSION};

#[test]
fn public_api_substrate_is_wired() {
    assert_eq!(VERSION, "0.1.0");

    let norm = ops::rms_norm(&[3.0, 4.0], None, 1e-6);
    assert_eq!(norm.len(), 2);

    let dequant = quant::dequant_q4_0_block(&[0x00, 0x3C, 0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
        0x98, 0x98, 0x98, 0x98, 0x98, 0x98, 0x98, 0x98, 0x98, 0x98]);
    assert_eq!(dequant[0], 0.0); // low nibble 8 -> 0
    assert!((dequant[16] - 1.0).abs() < 1e-6); // high nibble 9 -> +1

    let mut cache = KvCache::new(1, 2);
    cache.append(&[1.0, 2.0], &[3.0, 4.0]);
    assert_eq!(cache.len(), 1);

    let mut rng = Rng::new(11);
    assert!((0.0..1.0).contains(&rng.next_f32()));
}

// ---------------------------------------------------------------------------
// End-to-end pipeline: in-memory GGUF -> Config / Tokenizer / Model -> generate.
// Nothing is written to disk and no weights are committed.
// ---------------------------------------------------------------------------

use tiny_infer::gguf::Gguf;
use tiny_infer::model::{Config, GgufTensorSource, Model};
use tiny_infer::tokenizer::Tokenizer;

const TYPE_U32: u32 = 4;
const TYPE_F32: u32 = 6;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const DTYPE_F32: u32 = 0;
const DTYPE_Q4_0: u32 = 2;
const ALIGNMENT: usize = 32;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_string(out: &mut Vec<u8>, s: &str) {
    push_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
    push_string(out, key);
    push_u32(out, TYPE_U32);
    push_u32(out, v);
}

fn kv_f32(out: &mut Vec<u8>, key: &str, v: f32) {
    push_string(out, key);
    push_u32(out, TYPE_F32);
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_string_array(out: &mut Vec<u8>, key: &str, values: &[String]) {
    push_string(out, key);
    push_u32(out, TYPE_ARRAY);
    push_u32(out, TYPE_STRING);
    push_u64(out, values.len() as u64);
    for value in values {
        push_string(out, value);
    }
}

struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>,
    dtype: u32,
    payload: Vec<u8>,
}

/// Small deterministic F32 payload; values stay close to zero.
fn f32_payload(dims: &[u64]) -> Vec<u8> {
    let len: usize = dims.iter().map(|&d| d as usize).product();
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let value = ((i % 13) as f32 - 6.0) * 0.001;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Valid Q4_0 blocks: scale 1.0, nibbles alternating 0 and +1.
fn q4_0_payload(dims: &[u64]) -> Vec<u8> {
    let len: usize = dims.iter().map(|&d| d as usize).product();
    assert_eq!(len % 32, 0, "Q4_0 element count must be a multiple of 32");
    let mut out = Vec::with_capacity(len / 32 * 18);
    for _ in 0..(len / 32) {
        out.extend_from_slice(&0x3C00u16.to_le_bytes()); // f16 scale 1.0
        out.extend_from_slice(&[0x98u8; 16]);
    }
    out
}

/// Build a minimal but structurally valid Qwen2.5 GGUF v3 image entirely in
/// memory: 10 metadata entries (7 config + 3 tokenizer) and 12 tensors mixing
/// F32 and Q4_0 dtypes. With one "a b" merge the tokenizer vocabulary is
/// 256 bytes + 1 merge = 257, which is also the model's embedding vocab size.
fn build_gguf() -> Vec<u8> {
    const VOCAB: u64 = 257;
    const DIM: u64 = 8;
    const HIDDEN: u64 = 16;
    const N_HEADS: u64 = 4;
    const N_KV: u64 = 2;
    const HEAD_DIM: u64 = 2;

    let tokens: Vec<String> = (0..=255u8)
        .map(|b| format!("<0x{b:02x}>"))
        .chain(std::iter::once("ab".to_string()))
        .collect();
    let merges = vec!["a b".to_string()];

    let q = N_HEADS * HEAD_DIM; // 8
    let kv = N_KV * HEAD_DIM; // 4
    // GGUF v3 stores every 2-D weight as [in, out] (e.g. token_embd [dim, vocab]).
    // The shared GgufTensorSource transposes these into the decoder's [out, in] view.
    let specs = vec![
        TensorSpec { name: "token_embd.weight", dims: vec![DIM, VOCAB], dtype: DTYPE_F32, payload: f32_payload(&[DIM, VOCAB]) },
        TensorSpec { name: "output_norm.weight", dims: vec![DIM], dtype: DTYPE_F32, payload: f32_payload(&[DIM]) },
        TensorSpec { name: "output.weight", dims: vec![DIM, VOCAB], dtype: DTYPE_F32, payload: f32_payload(&[DIM, VOCAB]) },
        TensorSpec { name: "blk.0.attn_norm.weight", dims: vec![DIM], dtype: DTYPE_F32, payload: f32_payload(&[DIM]) },
        TensorSpec { name: "blk.0.attn_q.weight", dims: vec![DIM, q], dtype: DTYPE_Q4_0, payload: q4_0_payload(&[DIM, q]) },
        TensorSpec { name: "blk.0.attn_k.weight", dims: vec![DIM, kv], dtype: DTYPE_Q4_0, payload: q4_0_payload(&[DIM, kv]) },
        TensorSpec { name: "blk.0.attn_v.weight", dims: vec![DIM, kv], dtype: DTYPE_Q4_0, payload: q4_0_payload(&[DIM, kv]) },
        TensorSpec { name: "blk.0.attn_output.weight", dims: vec![q, DIM], dtype: DTYPE_F32, payload: f32_payload(&[q, DIM]) },
        TensorSpec { name: "blk.0.ffn_norm.weight", dims: vec![DIM], dtype: DTYPE_F32, payload: f32_payload(&[DIM]) },
        TensorSpec { name: "blk.0.ffn_gate.weight", dims: vec![DIM, HIDDEN], dtype: DTYPE_Q4_0, payload: q4_0_payload(&[DIM, HIDDEN]) },
        TensorSpec { name: "blk.0.ffn_up.weight", dims: vec![DIM, HIDDEN], dtype: DTYPE_Q4_0, payload: q4_0_payload(&[DIM, HIDDEN]) },
        TensorSpec { name: "blk.0.ffn_down.weight", dims: vec![HIDDEN, DIM], dtype: DTYPE_F32, payload: f32_payload(&[HIDDEN, DIM]) },
    ];

    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    push_u32(&mut b, 3); // version 3
    push_u64(&mut b, specs.len() as u64); // tensor_count
    push_u64(&mut b, 10); // metadata_kv_count

    kv_u32(&mut b, "qwen2.block_count", 1);
    kv_u32(&mut b, "qwen2.embedding_length", DIM as u32);
    kv_u32(&mut b, "qwen2.feed_forward_length", HIDDEN as u32);
    kv_u32(&mut b, "qwen2.attention.head_count", N_HEADS as u32);
    kv_u32(&mut b, "qwen2.attention.head_count_kv", N_KV as u32);
    kv_f32(&mut b, "qwen2.rope.freq_base", 100.0);
    kv_f32(&mut b, "qwen2.attention.layer_norm_rms_epsilon", 1e-5);
    kv_u32(&mut b, "tokenizer.ggml.vocab_size", VOCAB as u32);
    kv_string_array(&mut b, "tokenizer.ggml.tokens", &tokens);
    kv_string_array(&mut b, "tokenizer.ggml.merges", &merges);

    // Tensor offsets are relative to the aligned start of the data section.
    let mut offset = 0u64;
    for spec in &specs {
        push_string(&mut b, spec.name);
        push_u32(&mut b, spec.dims.len() as u32);
        for &dim in &spec.dims {
            push_u64(&mut b, dim);
        }
        push_u32(&mut b, spec.dtype);
        push_u64(&mut b, offset);
        offset += spec.payload.len() as u64;
    }

    let data_base = (b.len() + ALIGNMENT - 1) & !(ALIGNMENT - 1);
    b.resize(data_base, 0);
    for spec in &specs {
        b.extend_from_slice(&spec.payload);
    }
    b
}

#[test]
fn gguf_to_config_tokenizer_model_generate_end_to_end() {
    let bytes = build_gguf();
    let gguf = Gguf::parse(&bytes).expect("in-memory GGUF must parse");
    let config = Config::from_gguf(&gguf).expect("Qwen2 config must load");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer must load from GGUF");
    let source = GgufTensorSource { g: &gguf };
    let model = Model::from_source(&source, config).expect("model must build from GGUF tensors");

    assert_eq!(config.vocab_size, 257);
    assert_eq!(config.n_layers, 1);
    assert_eq!(model.config().vocab_size, config.vocab_size);
    assert!(tokenizer.vocab_size() >= 257);

    // Encode through GGUF ids and prefill the model with the resulting tokens.
    let prompt = tokenizer.encode_gguf("ab").expect("encode must succeed");
    assert_eq!(prompt, vec![256]); // "ab" is the merge, GGUF id 256
    let mut caches: Vec<KvCache> = (0..config.n_layers)
        .map(|_| KvCache::new(config.n_kv_heads, config.head_dim))
        .collect();
    let logits = model.prefill(&prompt, &mut caches);
    assert_eq!(logits.len(), config.vocab_size);
    assert!(logits.iter().all(|value| value.is_finite()));

    let first = model.generate(&prompt, 4, 0.8, 0.9, 123);
    let second = model.generate(&prompt, 4, 0.8, 0.9, 123);
    assert_eq!(first, second, "same seed must reproduce generation");
    assert_eq!(first.len(), prompt.len() + 4);
    assert_eq!(&first[..prompt.len()], &prompt[..]);
    assert!(first.iter().all(|&id| (id as usize) < config.vocab_size));

    // Tokenizer round-trip through the GGUF id space.
    assert_eq!(tokenizer.decode_gguf(&prompt).expect("decode must succeed"), "ab");
}
