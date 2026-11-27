# tiny-infer

[![CI](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/ibraramin/tiny-infer/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![publish dry-run](https://img.shields.io/badge/publish%20dry--run-PASS-brightgreen)](docs/adr/deep-flagship.md)

A from-scratch Rust LLM inference engine. **All four bursts are implemented**: GGUF loader, one
dense Qwen2.5 decoder, prefill/decode, CPU SIMD, streaming HTTP/SSE, a measured parity benchmark
vs pinned llama.cpp f16, an independently verified tokenizer, and a release bundle (CI, MIT
license, `v0.1.0` tag, demo GIF). See
`docs/adr/deep-flagship.md` for the selection, the oracle challenge and the benchmark plan, and
`blog/benchmark.md` for the real results.

> Published to `github.com/ibraramin/tiny-infer` on 2026-11-27 on explicit owner approval. The
> `v0.1.0` tag is a point-in-time release marker at this commit — there is **no hosted deployment
> or live inference URL**; this is a local inference engine whose showcase is this repository, the
> real `demo.gif`, and the measured results. No crate was uploaded to crates.io.

## Status

| Burst | Content | State |
|---|---|---|
| 1 | ADR, gate, scaffold, tensor ops, Q4_0/Q8_0 dequant, KV-cache, sampling, tests | DONE |
| 2 | GGUF loader, one dense decoder (Qwen2.5-0.5B), prefill/decode, CPU SIMD, streaming HTTP/SSE | DONE |
| 3 | Parity-vs-llama.cpp benchmark, `results/`, `blog/benchmark.md` | DONE |
| 4 | CI badge, MIT release tag `v0.1.0`, demo GIF, parallel review panel | DONE (tagged `v0.1.0` on owner approval 2026-11-26; repo published 2026-11-27) |
| 5 | Independent tokenizer differential + NaN/Inf falsification + publish-readiness | DONE (5/5 exact id match vs pinned llama.cpp; 9-case parity falsification gate) |

## What exists (bursts 1-3)

- `src/gguf.rs` — dependency-free GGUF v3 parser: metadata types, tensor infos, aligned data
  offsets, Q4_0/Q8_0/F16/F32 tensor views. Tests synthesize tiny GGUF buffers in memory.
- `src/model.rs` — one dense Qwen2.5 decoder: embedding, RMSNorm, grouped-query attention with
  per-layer KV-cache, SwiGLU FFN, LM head; `prefill`, `forward`, seeded `generate`. GGUF
  `[out, in]` weights are contracted with `matvec_transposed`; rotary embedding uses the
  **split-half** convention required by Qwen2.5/llama.cpp (the burst-1 `ops::rope` helper uses
  adjacent pairs and is deliberately not used by the decoder).
- `src/simd.rs` — AVX2/FMA matmul and decoder matvec with runtime feature detection and a
  portable scalar fallback; wired into every linear layer. `simd_backend()` reports the
  active kernel. `src/lib.rs` denies unsafe crate-wide; only this module opts back in narrowly.
- `src/tokenizer.rs` — thin adapter that **reuses the Phase 2 `byte-bpe` crate** (registry
  dependency since burst 4, no tokenizer duplication). GGUF token tables are normalized to
  byte-bpe's byte-prefix layout
  and token ids are remapped back to GGUF ids (`encode_gguf`/`decode_gguf`); unsupported layouts
  return a descriptive error rather than a silently wrong tokenizer.
- `src/server.rs` + `src/main.rs` — dependency-free HTTP/1.1 SSE server (`GET /generate?...`,
  `data:` frames + `[DONE]`) and a hand-parsed CLI; no model is downloaded or committed.

### Run

```bash
cargo test
cargo bench                      # writes results/microbench.txt
cargo run --release -- --model /path/to/qwen2.5-0.5b-Q4_0.gguf --prompt "Hello" --max-tokens 32
cargo run --release -- --model /path/to/qwen2.5-0.5b-Q4_0.gguf --port 8080
curl -N 'http://127.0.0.1:8080/generate?prompt=Hello&max_tokens=32'
```

From a source workspace with `scripts/gates/task-gate.sh`, the full Definition of Done is
`cargo test --quiet`, `cargo bench --quiet`, `python3 tools/parity.py check`,
`python3 tools/test_parity_check.py`, and `cargo publish --dry-run --allow-dirty`.

Model weights are deliberately gitignored. Download a Qwen2.5-0.5B GGUF (Apache-2.0) separately
and record the URL/license; supported quantizations are Q4_0/Q8_0/F16/F32.

## Demo

[`demo.gif`](demo.gif) is a 20-40s terminal capture of a **real** Qwen2.5-0.5B fp16 generation
(pinned GGUF sha256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`) followed
by `python3 tools/parity.py check`. Command output is captured from a real run, never invented;
short captions and on-screen dwell times are descriptive/presentation-only. Regenerate with:

```bash
python3 tools/make_demo_gif.py --model /path/to/qwen2.5-0.5b-instruct-fp16.gguf
python3 tools/test_parity_check.py    # falsification tests for the parity gate
```

## Honest benchmark policy

The headline result is **numerical parity**, not speed: logits and sampling distributions must
match llama.cpp f16 over a fixed prompt suite, with throughput reported only as "within X% at
equal quant/threads/context." Publish the pinned llama.cpp commit, hardware, quant, threads,
context, raw JSON and exact commands. No invented numbers, no placeholders in the README/blog.

`results/microbench.txt` holds synthetic microbenchmarks only — **not** the headline benchmark.
They are printed as measured; on this machine the AVX2 matmul was *slower* than the scalar
reference at 128³, so no speedup is claimed.

**Measured burst-3 result (see `blog/benchmark.md`):** against pinned llama.cpp `v1.0.0`
f16 (commit `b1b770d`) on Qwen2.5-0.5B fp16 GGUF, 4 threads, context 512, 5 prompts:
top-1 and top-5 agreement 5/5, mean KL 3.3e-6, worst single-logit difference 0.0437,
cosine 0.9999986. Greedy decode throughput was 8.87 tok/s here vs llama.cpp's 41.35
tok/s (21.5%) — **no speedup is claimed**; the claim is numerical parity. Raw data:
`results/parity.json`, `results/parity.txt`. Run `python3 tools/parity.py check` to
re-verify the pre-registered thresholds.

## Hard non-goals (scope caps)

No MoE, multimodal, paged attention, GPU/CUDA/Metal, continuous batching, multi-architecture
parity, and no committed model weights. One dense decoder only (Qwen2.5-0.5B, Apache-2.0 GGUF).

## Known limits

- Parity against llama.cpp f16 **is measured** (burst 3) with pinned commit/quant/threads/context;
  both engines are fed the same token ids, so the byte-bpe adapter's own tokenization remains a
  separate verification item. That gap is now closed by an independent differential against the
  pinned llama.cpp tokenizer on the real GGUF — see `results/tokenizer-verification.md` (5/5 exact
  id match + decode round-trips) and regenerate with `python3 tools/verify_tokenizer.py`. GGUF
  dims are `[ne0, ne1]` (ggml order); `GgufTensorSource`
  validates that order and passes flat bytes through unchanged. Qwen2.5 QKV biases are now
  loaded (optional) and applied before RoPE.
- GGUF token tables are normalized into byte-bpe's merge-order vocabulary (`256+rank`) and ids
  are remapped back to GGUF ids; Qwen's GPT-2 byte alphabet is inverted to raw bytes. A merge
  whose parents are not already known returns an error instead of guessing. Byte-fallback tokens
  that resolve to invalid UTF-8 still error on decode (no lossy decoding yet).
- aarch64 falls back to the portable scalar kernel (no NEON kernel yet).
- Crate publication: the owner chose N/A on 2026-11-26 when the dry run exited 101; that premise
  became stale the same day when the other writer published `byte-bpe` v0.1.1 (crates.io API
  `max_version = 0.1.1`). **On new evidence the owner reinstated the publish check**: the
  dependency now resolves from the registry (a standalone checkout builds in CI), and
  `cargo publish --dry-run --allow-dirty` exits **0** (34 files packaged; upload aborted by the
  dry run). No real `cargo publish` has been performed — the repository is public, but this crate
  is not on crates.io.

[owner: orchestrator]
