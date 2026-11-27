# tiny-infer vs llama.cpp: numerical parity, not speed

**Date:** 2026-11-25
**Headline:** tiny-infer's final-position logits match pinned llama.cpp f16 over a fixed
5-prompt suite: **top-1 and top-5 agreement 5/5, mean KL 3.3e-6, worst single-logit
difference 0.0437**, cosine 0.9999986. Throughput is **not** the headline: tiny-infer
reaches ~21.5% of the reference's greedy tok/s at equal threads/quant/context, and we
make no speed claim.

This is the oracle-mitigation benchmark from `docs/adr/deep-flagship.md`: the point is
to convert a from-scratch decoder's fuzzy correctness into a reproducible numerical
claim. All numbers below were measured on this machine; raw data is
[`results/parity.json`](../results/parity.json) and [`results/parity.txt`](../results/parity.txt).

## Pinned setup

| Item | Value |
|---|---|
| Reference | llama.cpp, tag `v1.0.0`, checked-out commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (CPU-only build, `LLAMA_CURL=OFF`, UI/server/tools off) |
| Model | `qwen2.5-0.5b-instruct-fp16.gguf` (Apache-2.0), sha256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc` |
| On-disk quant | F16 GGUF (both engines read the same file) |
| Hardware | AMD Ryzen 7 6800HS Creator Edition, 16 logical cores, CachyOS |
| Threads / context | 4 / 512, identical for both engines |
| Toolchain | rustc 1.92.0, g++ 16.2.1, CMake 4.5.1 |
| Prompts | 5 fixed short English prompts, see [`tools/prompts.txt`](../tools/prompts.txt) |

The model is downloaded separately and gitignored; no weights are committed.

## Method

1. The pinned llama.cpp C probe ([`tools/parity_llama.cpp`](../tools/parity_llama.cpp))
   tokenizes each prompt with the model's own tokenizer (`add_special=true`), decodes
   it in a **fresh context** (no KV carry-over), and writes the token ids and final
   logits with `%.9e`.
2. The tiny-infer harness ([`examples/parity_dump.rs`](../examples/parity_dump.rs))
   loads the same GGUF and computes logits for **the same token ids**. Feeding identical
   ids isolates transformer math from tokenizer differences; tokenizer parity is not
   separately claimed here.
3. [`tools/parity.py`](../tools/parity.py) compares the logit vectors: max/mean absolute
   difference, RMSE, softmax KL divergence, cosine similarity, top-1 and top-5 agreement.
   Criteria were fixed before measurement (`max_abs <= 0.05`, `mean_KL <= 0.01`,
   top-1 agreement 100%, top-5 overlap >= 80%).

Both engines compute in f32 from the same F16 weights. This is a parity test of the
math and layout, not a bit-exactness test.

## Measured results

| Prompt | max abs logit diff | KL(llama‖tiny) | cosine | top-1 | top-5 |
|---|---|---|---|---|---|
| Hello | 0.00211 | 6.1e-8 | 1.000000 | match | 5/5 |
| The capital of France is | 0.01380 | 2.5e-6 | 1.000000 | match | 5/5 |
| 1 + 1 = | 0.02375 | 8.7e-7 | 0.999999 | match | 5/5 |
| Rust is a programming language for | 0.01216 | 1.8e-6 | 1.000000 | match | 5/5 |
| The quick brown fox jumps over the lazy dog | 0.04373 | 1.1e-5 | 0.999995 | match | 5/5 |
| **Aggregate** | **0.04373 worst** | **3.3e-6 mean** | **0.9999986** | **5/5 (100%)** | **5/5 (100%)** |

`python3 tools/parity.py check` exits 0 on these numbers. The gate compares against the
pre-registered module constants in `tools/parity.py`, never against the `thresholds` block inside
the report; a drifted report fails. `python3 tools/test_parity_check.py` falsifies that wiring.

## Throughput (secondary, not a claim of speed)

Greedy decode of 32 tokens on the first prompt, same 4 threads, same F16 GGUF,
context 512: **llama.cpp 41.35 tok/s; tiny-infer 8.87 tok/s; ratio 21.5%**.
The oracle challenge predicted exactly this structural loss. The honest framing is
therefore "numerical parity with the reference, at a fraction of its throughput," not
"faster than llama.cpp". No batching, GPU, speculative decoding, or continuous
batching is implemented (all hard non-goals).

## What the real-model run exposed

Synthetic burst-2 fixtures had hidden two bugs that only a real Qwen2.5 GGUF revealed:

1. **Embedding dim/vocab swap.** `Config::from_gguf` read `token_embd.weight` dims in
   ggml order (`[ne0, ne1] = [896, 151936]`) as `[vocab, dim]`. The flat data was already
   in the engine's `[vocab, dim]` row-major order; only the interpretation was wrong.
   Fixed with a discriminating test that rejects the old layout.
2. **Missing QKV biases.** Qwen2.5 stores `attn_q/k/v.bias`; the burst-2 decoder ignored
   them. Now loaded optionally and added to Q/K/V before RoPE, so checkpoints without
   biases still work.

GGUF dims are `[fast, rows]`, so a 2-D weight `[896, 128]` is already the decoder's
`[out=128, in=896]` — the shared `GgufTensorSource` validates that order and passes
the flat bytes through unchanged. Both fixes are covered by unit tests; the end-to-end
integration fixture was updated to the real dim convention.

## Reproduce

```bash
# 1. pin and build the reference (CPU-only)
git clone --depth 1 --branch v1.0.0 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build-min -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build build-min --config Release -j"$(nproc)" --target llama

# 2. download the model (Apache-2.0)
curl -L -o qwen2.5-0.5b-instruct-fp16.gguf \
  'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf?download=true'
sha256sum qwen2.5-0.5b-instruct-fp16.gguf
# expect: 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc

# 3. build the probes (from projects/deep-flagship/)
g++ -O2 -std=c++17 -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
  tools/parity_llama.cpp -L<llama.cpp>/build-min/bin -lllama -lggml -lggml-base \
  -lggml-cpu -lm -Wl,-rpath,<llama.cpp>/build-min/bin -o parity_llama
cargo build --release --example parity_dump

# 4. run and compare
./parity_llama qwen2.5-0.5b-instruct-fp16.gguf tools/prompts.txt tokens.txt \
  llama_logits.txt 4 512 32
cargo run --release --example parity_dump -- --model qwen2.5-0.5b-instruct-fp16.gguf \
  --tokens tokens.txt --out tiny_logits.txt --decode-tokens 32
python3 tools/parity.py compare --llama llama_logits.txt --tiny tiny_logits.txt \
  --tokens tokens.txt --prompts tools/prompts.txt \
  --model 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc \
  --llama-commit b1b770d90d94cad9e9ea5b993bdbc383a522fb28 \
  --threads 4 --ctx 512 --llama-tps 41.3473 --tiny-tps 8.87
python3 tools/parity.py check
```

## Honest limits

- Fixed prompt suite (5 short prompts) on one machine; not a full perplexity sweep.
- Tokenizer parity is **not** independently claimed — both engines receive the same
  token ids from the pinned llama.cpp tokenizer. The byte-bpe adapter's own tokenization
  remains a separate verification item.
- Single-stream, CPU-only, f16-on-disk/f32-compute; no batching or GPU.
- All numbers are from the run described above; no placeholders or invented values.
