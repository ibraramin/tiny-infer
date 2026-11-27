//! Burst-3 parity harness (tiny-infer side).
//!
//! Loads a real GGUF and dumps final-position logits for the token-id sequences that
//! the pinned llama.cpp probe produced. Using the SAME token ids on both sides isolates
//! the transformer math from any tokenizer difference; tokenizer parity is reported
//! separately by `tools/parity.py` from the token-id lines.
//!
//! Input format (`--tokens`): one prompt per line, space-separated u32 token ids.
//! Output format (`--out`): one prompt per line, space-separated f32 logits, `{:.9e}`.
//!
//! Usage:
//!   cargo run --release --example parity_dump -- \
//!       --model /path/to/qwen2.5-0.5b-instruct-fp16.gguf \
//!       --tokens /path/to/tokens.txt --out /path/to/tiny_logits.txt
#![forbid(unsafe_code)]

use std::time::Instant;

use tiny_infer::gguf::Gguf;
use tiny_infer::kv_cache::KvCache;
use tiny_infer::model::{Config, GgufTensorSource, Model};

struct Options {
    model: String,
    tokens: String,
    out: String,
    decode_tokens: usize,
}

fn parse_args() -> Result<Options, String> {
    let mut model = None;
    let mut tokens = None;
    let mut out = None;
    let mut decode_tokens = 0usize;
    let mut args = std::env::args_os()
        .skip(1)
        .map(|s| s.to_string_lossy().into_owned());
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(value("--model")?),
            "--tokens" => tokens = Some(value("--tokens")?),
            "--out" => out = Some(value("--out")?),
            "--decode-tokens" => {
                let raw = value("--decode-tokens")?;
                decode_tokens = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --decode-tokens '{raw}': {e}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Options {
        model: model.ok_or("--model is required")?,
        tokens: tokens.ok_or("--tokens is required")?,
        out: out.ok_or("--out is required")?,
        decode_tokens,
    })
}

fn run(opts: &Options) -> Result<(), String> {
    let bytes = std::fs::read(&opts.model)
        .map_err(|e| format!("cannot read model '{}': {e}", opts.model))?;
    let gguf = Gguf::parse(&bytes).map_err(|e| format!("GGUF parse failed: {e}"))?;
    let config = Config::from_gguf(&gguf)?;
    let source = GgufTensorSource { g: &gguf };
    let model = Model::from_source(&source, config)?;

    let tokens_txt = std::fs::read_to_string(&opts.tokens)
        .map_err(|e| format!("cannot read tokens '{}': {e}", opts.tokens))?;
    let seqs: Vec<Vec<u32>> = tokens_txt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            line.split_whitespace()
                .map(|s| {
                    s.parse::<u32>()
                        .map_err(|e| format!("invalid token id '{s}': {e}"))
                })
                .collect::<Result<Vec<u32>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    if seqs.is_empty() {
        return Err("--tokens file contains no prompt sequences".to_string());
    }

    let mut output = String::new();
    let mut total_decode_tokens = 0usize;
    let decode_started = Instant::now();
    for (idx, tokens) in seqs.iter().enumerate() {
        let mut caches: Vec<KvCache> = (0..config.n_layers)
            .map(|_| KvCache::new(config.n_kv_heads, config.head_dim))
            .collect();
        // Mirror the engine's empty-prompt convention: conditioned on implicit BOS id 0.
        let prompt_len = tokens.len().max(1);
        let mut logits = if tokens.is_empty() {
            model.forward(0, 0, &mut caches)
        } else {
            model.prefill(tokens, &mut caches)
        };
        if logits.len() != config.vocab_size {
            return Err(format!(
                "prompt {idx}: logits length {} != vocab {}",
                logits.len(),
                config.vocab_size
            ));
        }
        // The parity artifact is the FINAL-PROMPT-POSITION logits. Capture them
        // before any greedy decode so the timing loop cannot perturb the dump.
        let prompt_logits = logits.clone();
        if opts.decode_tokens > 0 {
            for k in 0..opts.decode_tokens {
                // Greedy decode: parity of the argmax is the claim under test.
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .ok_or("empty logits during greedy decode")?;
                // Absolute position restarts at the prompt length for each prompt.
                let pos = prompt_len + k;
                logits = model.forward(next, pos, &mut caches);
                total_decode_tokens += 1;
            }
        }
        output.push_str(
            &prompt_logits
                .iter()
                .map(|v| format!("{v:.9e}"))
                .collect::<Vec<_>>()
                .join(" "),
        );
        output.push('\n');
    }

    std::fs::write(&opts.out, &output)
        .map_err(|e| format!("cannot write '{}': {e}", opts.out))?;
    eprintln!(
        "tiny-infer: dumped {} prompt logit lines, vocab={}",
        seqs.len(),
        config.vocab_size
    );
    if opts.decode_tokens > 0 {
        let secs = decode_started.elapsed().as_secs_f64();
        if secs > 0.0 && total_decode_tokens > 0 {
            eprintln!(
                "tiny-infer: greedy decode throughput: {:.2} tok/s ({} tokens, {:.3}s)",
                total_decode_tokens as f64 / secs,
                total_decode_tokens,
                secs
            );
        }
    }
    Ok(())
}

fn main() {
    let opts = match parse_args() {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("parity_dump: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&opts) {
        eprintln!("parity_dump: error: {e}");
        std::process::exit(1);
    }
}
