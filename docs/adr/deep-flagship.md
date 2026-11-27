# ADR: Phase 4 deep flagship selection

- Status: ACCEPTED by owner 2026-11-25; build burst 1 started 2026-11-25
- Owner: orchestrator (decision owned by Ibrar Amin)
- Session design: `docs/sessions/phase-4/deep-flagship.md`

## Context

One deep Rust AI-infra flagship must be built for entry-level corporate roles in Bangladesh
(equal web/backend + AI/ML split). The owner removed the time constraint: "as much time as it
takes, it's gotta be FLAGSHIP." Two candidates: A `tiny-infer` (from-scratch Rust LLM inference
engine) and B (from-scratch Rust HNSW vector DB). Research was run in two disjoint lanes
(candle/mistral.rs/llama.cpp; qdrant/lancedb/ANN benchmarks), reconciled, then challenged by an
oracle devil's advocate.

## Weighted criteria (re-scored after the time constraint was removed)

Weights: differentiation 0.30, recruitability 0.25, benchmark story 0.20, maintenance 0.15,
speed-to-demo 0.10. Scores 1-5 (5 best).

| Option | Rec | Speed | Diff | Bench | Maint | Total |
|---|---|---|---|---|---|---|
| A - `tiny-infer` | 4 | 2 | 5 | 5* | 2 | **4.00** |
| B - HNSW vector DB | 4 | 4 | 3 | 4 | 4 | **3.70** |

\* A's 5 is conditional on the mitigation below; without it the oracle scored A at 3.40 and the
decision would flip to B.

## Decision

Build **A `tiny-infer`**, with **numerical parity as the headline benchmark** and hard non-goals
that cap scope.

## Why

- The required skills appear verbatim in real AI-infra JDs (Rust runtime, KV cache, INT8/FP8,
  streaming); Rust-ML overlap 10k-30k engineers, +67% YoY postings, 15-20% premium
  ([Rust hiring report Q3 2026](https://rustjobs.dev/hiring-report-q3-2026),
  [Teradata JD](https://careers.teradata.com/jobs/220861/ai-infrastructure-engineer-generative-ai-model-serving-go-rust-gpu)).
- A from-scratch inference engine is rarer proof of systems depth than generic Python ML.
- B is commodity: hnswlib plus `hnsw` (175k downloads), `fast-hnsw` (72k), `hnsw-stable` (2026)
  already exist; a hand-rolled index loses on raw speed and would have to win on rigor alone
  ([crates.io hnsw search](https://crates.io/api/v1/crates?q=hnsw)).
- With unlimited time, B's "ships in weeks" advantage no longer decides the choice.

## Oracle devil's advocate (challenge + mitigation)

Strongest case against A: publishing tok/s against llama.cpp is a structural loss (the reference
is faster), and A's correctness is fuzzy versus B's objective recall@k-vs-exact-kNN oracle.
The challenge **stood** and changed the plan. Load-bearing mitigation: replace the throughput
headline with **logits and sampling-distribution parity versus llama.cpp f16 over a fixed prompt
suite**, reporting throughput only as "within X% at equal quant/threads/context," with pinned
commit, hardware, quant, raw JSON and commands. This converts A's fuzzy correctness into the
rigor story that actually differentiates. HNSW's equal-recall requirement is the same honesty
principle applied to a different domain.

## Hard non-goals (scope caps)

No MoE, multimodal, paged attention, GPU/CUDA/Metal, continuous batching, multi-architecture
parity, committed model weights. Scope: one dense decoder (Qwen2.5-0.5B, Apache-2.0 GGUF to
avoid the Llama AUP), CPU SIMD, Q4_0/Q8_0, KV-cache, temperature/top-p sampling, streaming,
HTTP/SSE serving so the artifact reads as backend work.

## What would change my mind

- **A -> B:** if the llama.cpp f16 logits oracle proves non-reproducible in this environment, or
  if target roles turn out to skew pure web/backend (the scraper's first run is the empirical
  check; BD abundance is still UNVERIFIED).
- **B -> A:** if the parity oracle works end-to-end, confirming A as the higher-signal artifact.

## Risks

- Rust roles are 80.8% senior/staff and only 3.8% junior; the flagship does not fix the
  application funnel. Applications and Phase 1-2 artifacts must continue in parallel.
- GGUF and llama.cpp are moving targets; pin the commit and quant in the benchmark.
- `/home` has ~29 GB free: fine for a 0.5B GGUF, not for SIFT1M-scale scratch datasets.
- AI-authored code honesty: say "I specified, directed, reviewed, owned correctness"; never
  imply human authorship of generated code.

## Burst 3 oracle outcome (2026-11-25)

The load-bearing mitigation **held**: against pinned llama.cpp `v1.0.0` f16
(commit `b1b770d`) on Qwen2.5-0.5B fp16 GGUF, tiny-infer matched top-1/top-5 on
5/5 prompts (mean KL 3.3e-6, worst single-logit diff 0.0437, cosine 0.9999986).
This confirms **A** under the "B -> A" clause: the logits oracle works end-to-end.
Throughput is ~21.5% of the reference at equal threads/quant/context and is
deliberately not the headline. Full method and raw data: `blog/benchmark.md`,
`results/parity.json`. The real GGUF run also exposed and fixed two burst-2 bugs
(embedding dim/vocab swap in ggml dim order; ignored Qwen2.5 QKV biases).

## Consequences

Build in staged work-bursts (one session each): (1) core math + scaffold + gate + ADR;
(2) model/tokenizer/engine/streaming/server; (3) parity benchmark + blog; (4) CI/release +
parallel review panel. `cargo publish --dry-run` may need `--allow-dirty` because no commit is
made without explicit owner approval. No invented benchmark numbers.

## Burst 4 outcome (2026-11-26)

- **CI:** `.github/workflows/ci.yml` runs `cargo test --lib --tests`, `cargo bench`,
  `python3 tools/parity.py check` and `python3 tools/test_parity_check.py` on push/PR; a README
  badge points at that workflow on the intended public repo (renders after publication).
- **Release:** MIT `LICENSE` present from burst 1; annotated `v0.1.0` tag created at the final
  burst-4 commit on explicit owner approval. On further explicit owner approval the repo was
  published to `github.com/ibraramin/tiny-infer` on 2026-11-27 (`main` + annotated tag pushed); the
  CV repo itself has no remote and was never pushed.
- **Publish:** the owner first chose N/A on 2026-11-26 when `cargo publish --dry-run` exited
  101 because `byte-bpe` appeared unpublished. New evidence reversed the premise: `byte-bpe`
  v0.1.1 is live on crates.io (API `max_version = 0.1.1`, checked 2026-11-26). On that evidence
  the owner **reinstated the publish check**. `Cargo.toml` now takes `byte-bpe = "0.1.1"` from
  the registry instead of `../bpe-rs` by path, so a standalone checkout and CI can resolve it;
  `cargo publish --dry-run --allow-dirty` exits **0** (34 files packaged; upload aborted by dry
  run). No feature-gating and no real `cargo publish` to crates.io; the tokenizer adapter is
  unchanged. The repository (not the crate) was published on owner approval 2026-11-27.
- **Demo:** `demo.gif`, 20-40s, captured from a real fp16 Qwen2.5-0.5B run at the pinned GGUF
  sha256 (already on disk, hash verified) plus the parity gate; regenerated by
  `tools/make_demo_gif.py`. Captions and timing are presentation-only; command output is real.
- **Gate hardening (R3 carry-over closed):** `parity.py check` now compares metrics against its
  pre-registered module constants and rejects any report whose `thresholds` block drifts;
  `tools/test_parity_check.py` falsifies both tampering paths and provenance tampering.
- **Carry-over closed:** the byte-bpe adapter's own tokenization was independently verified in
  2026-11-27 — 5/5 exact id equality + decode round-trips against the pinned llama.cpp tokenizer
  on the real GGUF (`results/tokenizer-verification.md`). Phase 3 `agentic-build-lab` remains HELD
  by owner decision.
