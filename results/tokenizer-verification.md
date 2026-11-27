# tiny-infer tokenizer verification (real measurements)

Source: generated from pinned GGUF sha256 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc and llama.cpp commit b1b770d90d94cad9e9ea5b993bdbc383a522fb28 (no wall-clock timestamp; byte-stable across runs)

Independent differential: the adapter's own `Tokenizer::encode_gguf` on the real
GGUF versus the pinned llama.cpp tokenizer (`parity_llama`). No token ids are
pre-fed to either side; both read the same normalized prompt file.

## Pinned provenance

- GGUF: `/var/tmp/opencode/parity/qwen2.5-0.5b-instruct-fp16.gguf`
- GGUF sha256: `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc` (verified by this run)
- llama.cpp checkout: `/var/tmp/opencode/parity/llama.cpp`
- llama.cpp commit: `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (verified via `git rev-parse HEAD`)
- Reference oracle: `/var/tmp/opencode/parity/parity_llama`
- Oracle sha256: `213521a632496bf9f5543a4df4cc4acc3e630c9ddc7d1d2cb84585066c26db8c` (verified by this run)
- Threads: 4
- Context: 512
- Prompts: `prompts.txt` (5 non-empty lines)
- Reference ids: pinned `parity_llama` tokenizer on the real GGUF
- Adapter ids: `tiny_infer::tokenizer::Tokenizer::encode_gguf` via
  `cargo run --quiet --example tokenizer_dump`
- Decode round-trip: `decode_gguf(encode_gguf(prompt)) == prompt`

## Per-prompt differential

| # | Prompt | Reference ids | Adapter ids | Match | Decode round-trip |
|---|--------|---------------|-------------|-------|-------------------|
| 1 | `Hello` | `9707` | `9707` | match YES | OK |
| 2 | `The capital of France is` | `785 6722 315 9625 374` | `785 6722 315 9625 374` | match YES | OK |
| 3 | `1 + 1 =` | `16 488 220 16 284` | `16 488 220 16 284` | match YES | OK |
| 4 | `Rust is a programming language for` | `49 590 374 264 15473 4128 369` | `49 590 374 264 15473 4128 369` | match YES | OK |
| 5 | `The quick brown fox jumps over the lazy dog` | `785 3974 13876 38835 34208 916 279 15678 5562` | `785 3974 13876 38835 34208 916 279 15678 5562` | match YES | OK |

## Verdict

5/5 prompts match on exact token ids; 5/5 decode round-trips OK. PASS
