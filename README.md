# tiny-infer

[![CI](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/tag/ibraramin/tiny-infer)](https://github.com/ibraramin/tiny-infer/tags)

**A from-scratch Rust inference engine for Qwen2.5 GGUF models on CPU.** tiny-infer loads a GGUF file, tokenizes a prompt, prefills the transformer, decodes tokens one at a time and serves them over streaming HTTP/SSE. The parser, dequantization, transformer math, KV cache, sampling and server are all in this crate, with no inference framework behind them.

It is built for developers who want a compact inference path they can read end to end, from bytes on disk to streamed token ids, and check against a pinned reference implementation.

[![Launch video](docs/assets/brag.jpg)](docs/assets/brag.mp4)

https://github.com/ibraramin/tiny-infer/raw/main/docs/assets/brag.mp4


![Project showcase](https://github.com/ibraramin/tiny-infer/releases/download/v0.1.0/showcase.gif)

The launch video is an abstract walk from a local GGUF file to a streamed token, with a pinned llama.cpp f16 reference trace converging onto the tiny-infer trace. The figures on screen come from `results/parity.json`; the waveform is illustrative. The showcase above is a terminal recording of a pinned-GGUF Qwen2.5-0.5B generation followed by the parity gate.

## Key capabilities

- **GGUF v3 loader** (`src/gguf.rs`): dependency-free reader for metadata, tensor infos and aligned data offsets, with Q4_0, Q8_0, F16 and F32 tensor views. Malformed input returns errors rather than panicking.
- **Dense Qwen2.5 decoder** (`src/model.rs`): embeddings, RMSNorm, grouped-query attention with a per-layer KV cache, SwiGLU feed-forward network and LM head, using split-half rotary embedding.
- **Prefill and incremental decode**: the prompt is processed once through `prefill`, then each sampled token advances the cache through `forward`. No recomputation of the prompt on every generated token.
- **CPU SIMD** (`src/simd.rs`): AVX2 and FMA matmul and matvec kernels with runtime feature detection and a portable scalar fallback. Unsafe code is denied at the crate root and enabled only inside this module.
- **Streaming HTTP/SSE** (`src/server.rs`): a dependency-free HTTP/1.1 server with `GET /generate`, `data: {"token_id":N}` frames and a `data: [DONE]` terminator.
- **Quantization and sampling** (`src/quant.rs`, `src/sampling.rs`): llama.cpp-compatible Q4_0/Q8_0 block dequantization into row-major `f32` weights, plus deterministic temperature and top-p sampling from a seeded xorshift64* generator.
- **Tokenizer adapter** (`src/tokenizer.rs`): normalizes GGUF token tables and remaps token ids back to GGUF ids using the [`byte-bpe`](https://crates.io/crates/byte-bpe) registry crate. Unsupported layouts return a descriptive error.

Model weights are supplied locally and gitignored. No weights are downloaded by the binary or committed to the repository.

## Quick start

```bash
git clone https://github.com/ibraramin/tiny-infer.git
cd tiny-infer

cargo test
cargo build --release

# Qwen2.5-0.5B-Instruct GGUF, Apache-2.0. Verify the pinned file before use.
curl -L -o qwen2.5-0.5b-instruct-fp16.gguf \
  'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf?download=true'
sha256sum qwen2.5-0.5b-instruct-fp16.gguf
# 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc

# One-shot generation from the CLI
cargo run --release -- --model ./qwen2.5-0.5b-instruct-fp16.gguf --prompt "Hello" --max-tokens 32 --seed 42
```

Start the server and stream from a second terminal:

```bash
cargo run --release -- --model ./qwen2.5-0.5b-instruct-fp16.gguf --port 8080
curl -N 'http://127.0.0.1:8080/generate?prompt=Hello&max_tokens=32&seed=42'
```

Supported on-disk quantizations: Q4_0, Q8_0, F16 and F32. Run `cargo run --release -- --help` for all CLI flags.

## Usage example

The CLI prints the generated GGUF token ids and the decoded text:

```bash
cargo run --release -- --model ./qwen2.5-0.5b-instruct-fp16.gguf \
  --prompt "The capital of France is" --max-tokens 16 --temperature 0.8 --top-p 0.9 --seed 42
```

The SSE endpoint emits one JSON frame per token, then closes the stream:

```text
data: {"token_id":9707}

data: {"token_id":271}

data: [DONE]
```

## Architecture

The crate is rooted at `src/lib.rs`, which exports every module and denies unsafe code crate-wide.

```mermaid
flowchart LR
    A["Local GGUF file"] --> B["GGUF v3 parser"]
    B --> C["Tensor views Q4_0 / Q8_0 / F16 / F32"]
    B --> D["Tokenizer adapter"]
    C --> E["Dequantization to row-major f32"]
    D --> F["Prompt token ids"]
    E --> G["Prefill then incremental decode"]
    F --> G
    G --> H["Per-layer KV cache"]
    H --> G
    G --> I["Seeded temperature / top-p sampling"]
    I --> J["CLI output"]
    I --> K["HTTP/1.1 SSE stream"]
```

| File | Role |
|---|---|
| `src/lib.rs` | Crate root, module exports and version constant |
| `src/main.rs` | CLI argument parsing and generation/server entry point |
| `src/gguf.rs` | GGUF v3 metadata and tensor reader |
| `src/quant.rs` | Q4_0/Q8_0 dequantization and F16/F32 conversion |
| `src/ops.rs` | Minimal row-major `f32` numerical operators |
| `src/model.rs` | Dense Qwen2.5 decoder, prefill and generation |
| `src/kv_cache.rs` | Incremental per-layer key/value cache |
| `src/simd.rs` | AVX2/FMA kernels with runtime detection and scalar fallback |
| `src/tokenizer.rs` | `byte-bpe`-backed GGUF tokenizer adapter |
| `src/sampling.rs` | Seeded temperature and top-p sampling |
| `src/server.rs` | HTTP/1.1 transport and server-sent events |

## Verified parity

The measured claim is **numerical parity with pinned llama.cpp f16**, not speed. Setup: llama.cpp commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (CPU-only build), `qwen2.5-0.5b-instruct-fp16.gguf` with sha256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`, 4 threads, context 512, 5 fixed prompts. Both engines compute in f32 from the same F16 weights, so this tests math and layout rather than bit-exactness.

| Check | Measured result |
|---|---|
| Top-1 agreement | 5/5 |
| Top-5 overlap | 5/5 |
| Mean KL divergence | 3.3e-6 |
| Worst single-logit absolute difference | 0.04373 |
| Mean cosine similarity | 0.9999986 |
| Tokenizer differential vs pinned llama.cpp tokenizer | 5/5 exact token-id match, 5/5 decode round-trips |
| Parity-gate falsification | 9 cases pass |

The logit comparison feeds both engines identical token ids, isolating transformer math from tokenization. The tokenizer check separately runs the adapter's own `encode_gguf` against the pinned llama.cpp tokenizer on the real GGUF.

Raw data and method: [`results/parity.json`](results/parity.json), [`results/parity.txt`](results/parity.txt), [`results/tokenizer-verification.md`](results/tokenizer-verification.md) and [`blog/benchmark.md`](blog/benchmark.md).

### Throughput, for transparency only

For greedy decode of 32 tokens on the first prompt at equal threads, quantization and context, tiny-infer measured **8.87 tok/s** against llama.cpp's **41.35 tok/s**, or **21.5%** of the reference throughput. No speedup is claimed. The headline is parity with the reference at a fraction of its throughput. Source: [`results/parity.json`](results/parity.json).

## Scope

- One dense decoder architecture: Qwen2.5-0.5B. No MoE, multimodal support, paged attention, continuous batching or multi-architecture parity.
- CPU only. No GPU backends or wasm target; non-x86 systems use the scalar kernel.
- Parity is measured on one machine over a fixed 5-prompt suite, not a full perplexity sweep.
- Single-stream inference with a locally supplied GGUF. There is no hosted deployment or live inference URL; this repository is the artifact.
- Released as the `v0.1.0` Git tag. The crate is not published to crates.io.

## Verify locally

```bash
cargo test --quiet
cargo bench --quiet
python3 tools/parity.py check
python3 tools/test_parity_check.py
```

`tools/parity.py check` re-verifies the committed report against pre-registered thresholds in the tool, and `tools/test_parity_check.py` falsifies that gate. Both read the checked-in `results/` files and need no model. `python3 tools/verify_tokenizer.py` regenerates the tokenizer differential and requires the local pinned GGUF and a built llama.cpp oracle.

## License and links

MIT. See [LICENSE](LICENSE). The Qwen2.5 GGUF model is Apache-2.0 and supplied by the user; no model weights are committed here.

- [Repository](https://github.com/ibraramin/tiny-infer)
- [Benchmark write-up](blog/benchmark.md)
- [Parity data](results/parity.json)
- [Releases and tags](https://github.com/ibraramin/tiny-infer/tags)

<!-- VIDEO RENDER TEST -->
<video src="https://github.com/ibraramin/tiny-infer/raw/main/docs/assets/brag.mp4" controls width="640"></video>
<video src="https://raw.githubusercontent.com/ibraramin/tiny-infer/main/docs/assets/brag.mp4" controls width="640"></video>
