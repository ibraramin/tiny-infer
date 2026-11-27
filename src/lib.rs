//! `tiny-infer` - a from-scratch Rust LLM inference engine.
//!
//! Burst 1 provides the numerical substrate (ops, quantization, KV-cache, sampling).
//! Burst 2 adds a GGUF loader, one dense Qwen2.5 decoder, CPU SIMD, a tokenizer
//! adapter, and streaming HTTP/SSE serving.
//!
//! Unsafe is denied crate-wide; the SIMD module relaxes it narrowly with runtime
//! feature detection and a scalar fallback.
#![deny(unsafe_code)]

pub mod gguf;
pub mod kv_cache;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sampling;
pub mod server;
pub mod simd;
pub mod tokenizer;

/// Crate version, derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
