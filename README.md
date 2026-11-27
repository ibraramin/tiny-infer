# tiny-infer

[![CI](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A from-scratch Rust LLM inference engine that loads Qwen2.5 GGUF models on CPU and generates tokens end to end — parser, transformer math, quantization, sampling and a streaming server — with no inference framework.

<video src="demo.mp4" autoplay loop muted playsinline width="100%"></video>

[GIF version](demo.gif)

*Real terminal capture of a pinned-GGUF Qwen2.5-0.5B generation followed by the parity gate. Command output is real; captions and on-screen dwell time are presentation-only.*

## What it does

- **GGUF v3 parser** (`src/gguf.rs`) — dependency-free reader for metadata, tensor infos and aligned data offsets, with Q4_0/Q8_0/F16/F32 tensor views; malformed input returns errors instead of panicking.
- **Dense Qwen2.5 decoder** (`src/model.rs`) — embeddings, RMSNorm, grouped-query attention with a per-layer KV cache, SwiGLU FFN and LM head; prefill plus incremental decode with split-half rotary embedding.
- **Quantization** (`src/quant.rs`) — llama.cpp-compatible Q4_0/Q8_0 block dequantization into row-major `f32` weights.
- **CPU SIMD** (`src/simd.rs`) — AVX2/FMA matmul and decoder matvec with runtime feature detection and a portable scalar fallback; `unsafe` is denied crate-wide and opted into only in this module.
- **Tokenizer adapter** (`src/tokenizer.rs`) — normalizes GGUF token tables and remaps token ids back to GGUF ids. It **reuses the [`byte-bpe`](https://crates.io/crates/byte-bpe) registry crate** rather than duplicating a tokenizer; unsupported layouts return a descriptive error.
- **Serving and CLI** (`src/server.rs`, `src/main.rs`) — dependency-free HTTP/1.1 server-sent events (`GET /generate`, `data:` frames and `[DONE]`) and a hand-written CLI; no model is downloaded or embedded.
- **Seeded sampling** (`src/sampling.rs`) — deterministic temperature and nucleus (top-p) sampling from a seeded xorshift64* generator for reproducible runs.

Model weights are supplied by the user and gitignored; nothing is committed to the repository.

## Quick start

```bash
cargo test
cargo build --release

# Download a Qwen2.5-0.5B GGUF (Apache-2.0) yourself; weights are gitignored.
curl -L -o qwen2.5-0.5b-instruct-fp16.gguf \
  'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf?download=true'
sha256sum qwen2.5-0.5b-instruct-fp16.gguf
# expect 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc

# CLI generation
cargo run --release -- --model ./qwen2.5-0.5b-instruct-fp16.gguf --prompt "Hello" --max-tokens 32

# SSE server, then stream from another terminal
cargo run --release -- --model ./qwen2.5-0.5b-instruct-fp16.gguf --port 8080
curl -N 'http://127.0.0.1:8080/generate?prompt=Hello&max_tokens=32'
```

Supported on-disk quantizations: Q4_0, Q8_0, F16 and F32.

## Verified correctness

The headline claim is **numerical parity** against pinned llama.cpp f16 (commit `b1b770d`, Qwen2.5-0.5B fp16 GGUF, 4 threads, context 512, 5 fixed prompts), not speed.

| Check | Result |
|---|---|
| Top-1 agreement | 5/5 |
| Top-5 overlap | 5/5 |
| Mean KL divergence | 3.3e-6 |
| Worst single-logit absolute difference | 0.0437 |
| Mean cosine similarity | 0.9999986 |
| Tokenizer differential vs pinned llama.cpp tokenizer | 5/5 exact token-id match, 5/5 decode round-trips |
| Parity-gate falsification | 9 cases pass |

Raw data and method: [`results/parity.json`](results/parity.json), [`results/parity.txt`](results/parity.txt), [`results/tokenizer-verification.md`](results/tokenizer-verification.md) and [`blog/benchmark.md`](blog/benchmark.md). The tokenizer check runs the adapter's own `encode_gguf` against the pinned llama.cpp tokenizer on the real GGUF, so tokenization is verified independently of the logit comparison (where both engines receive identical token ids).

## Performance (honest)

Greedy decode of 32 tokens on the first prompt at equal threads, quantization and context: **tiny-infer 8.87 tok/s** vs **llama.cpp 41.35 tok/s** — **21.5%** of the reference throughput. **No speedup is claimed.** Throughput is reported only for transparency; the claim is numerical parity with the reference. Numbers from [`results/parity.json`](results/parity.json).

## Architecture

A small, layered crate rooted at `src/lib.rs` (all modules exported, `unsafe` denied crate-wide):

| File | Role |
|---|---|
| `src/lib.rs` | Crate root; module exports and version constant |
| `src/main.rs` | CLI argument parsing and SSE server entry point |
| `src/gguf.rs` | GGUF v3 metadata and tensor reader |
| `src/quant.rs` | Q4_0/Q8_0 dequantization and F16/F32 conversion |
| `src/ops.rs` | Minimal row-major `f32` numerical operators |
| `src/model.rs` | Dense Qwen2.5 decoder, prefill and generation |
| `src/kv_cache.rs` | Incremental per-layer key/value cache |
| `src/simd.rs` | AVX2/FMA kernels with runtime detection and scalar fallback |
| `src/tokenizer.rs` | `byte-bpe`-backed GGUF tokenizer adapter |
| `src/sampling.rs` | Seeded temperature/top-p sampling |
| `src/server.rs` | HTTP/1.1 transport and server-sent events |

## Limitations

- One dense decoder only (Qwen2.5-0.5B); no MoE, multimodal, paged attention, continuous batching or multi-architecture parity.
- CPU only: no GPU (CUDA/Metal), no wasm target; non-x86 architectures fall back to the scalar kernel.
- Parity is measured on one machine over a fixed 5-prompt suite — not a full perplexity sweep.
- Model weights are not committed; the user downloads a GGUF and supplies it locally.
- No hosted deployment or live inference URL — this repository is the artifact.

## Reproduce

```bash
cargo test --quiet
cargo bench --quiet
python3 tools/parity.py check
python3 tools/test_parity_check.py
```

`python3 tools/parity.py check` re-verifies the committed report against the pre-registered thresholds, and `tools/test_parity_check.py` falsifies that gate — both run from the checked-in `results/` files without a model. `python3 tools/verify_tokenizer.py` regenerates the tokenizer differential and needs the local pinned GGUF and a built llama.cpp oracle.

## License

MIT — see [LICENSE](LICENSE). Model weights are Apache-2.0 and supplied by the user; none are committed.

v0.1.0 is a point-in-time tag; no crate was published to crates.io.
