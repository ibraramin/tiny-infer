//! Independent tokenizer verification (tiny-infer side).
//!
//! Dumps the adapter's OWN `Tokenizer::encode_gguf` ids for a fixed prompt
//! corpus, using a real GGUF loaded through the public API. Unlike the burst-3
//! parity dump, no token ids are pre-fed: this is the adapter's tokenizer under
//! test, to be compared against the pinned llama.cpp tokenizer by
//! `tools/verify_tokenizer.py`.
//!
//! `--roundtrip-out` is optional: when supplied, one decoded string per prompt
//! is written there (`decode_gguf(encode_gguf(prompt))`) so the generator can
//! verify decode round-trips without reimplementing token decoding in Python.
//!
//! Usage:
//!   cargo run --quiet --example tokenizer_dump -- \
//!       --model /path/to/qwen2.5-0.5b-instruct-fp16.gguf \
//!       --prompts tools/prompts.txt \
//!       --out /tmp/adapter_ids.txt \
//!       [--roundtrip-out /tmp/adapter_decoded.txt]
#![forbid(unsafe_code)]

use std::path::PathBuf;

use tiny_infer::gguf::Gguf;
use tiny_infer::tokenizer::Tokenizer;

struct Options {
    model: PathBuf,
    prompts: PathBuf,
    out: PathBuf,
    roundtrip_out: Option<PathBuf>,
}

fn parse_args() -> Result<Options, String> {
    let mut model = None;
    let mut prompts = None;
    let mut out = None;
    let mut roundtrip_out = None;
    let mut args = std::env::args_os()
        .skip(1)
        .map(|s| s.to_string_lossy().into_owned());
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            args.next().ok_or_else(|| format!("{flag} requires a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--prompts" => prompts = Some(PathBuf::from(value("--prompts")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--roundtrip-out" => {
                roundtrip_out = Some(PathBuf::from(value("--roundtrip-out")?))
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Options {
        model: model.ok_or("--model is required")?,
        prompts: prompts.ok_or("--prompts is required")?,
        out: out.ok_or("--out is required")?,
        roundtrip_out,
    })
}

fn run(opts: &Options) -> Result<(), String> {
    let bytes = std::fs::read(&opts.model)
        .map_err(|e| format!("cannot read model '{}': {e}", opts.model.display()))?;
    let gguf = Gguf::parse(&bytes).map_err(|e| format!("GGUF parse failed: {e}"))?;
    let tokenizer =
        Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer load failed: {e}"))?;

    let corpus = std::fs::read_to_string(&opts.prompts)
        .map_err(|e| format!("cannot read prompts '{}': {e}", opts.prompts.display()))?;
    // Normalize each line exactly as the Python generator and the C++ oracle do:
    // trim leading/trailing whitespace, then drop empty (whitespace-only) lines.
    let prompts: Vec<&str> = corpus
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if prompts.is_empty() {
        return Err("--prompts file contains no non-empty prompt lines".to_string());
    }

    let do_roundtrip = opts.roundtrip_out.is_some();
    let mut ids_out = String::new();
    let mut decoded_out = String::new();
    for (index, prompt) in prompts.iter().enumerate() {
        let ids = tokenizer
            .encode_gguf(prompt)
            .map_err(|e| format!("prompt {index}: encode_gguf failed: {e}"))?;
        ids_out.push_str(
            &ids.iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(" "),
        );
        ids_out.push('\n');

        if do_roundtrip {
            let decoded = tokenizer
                .decode_gguf(&ids)
                .map_err(|e| format!("prompt {index}: decode_gguf failed: {e}"))?;
            decoded_out.push_str(&decoded);
            decoded_out.push('\n');
        }
    }

    std::fs::write(&opts.out, &ids_out)
        .map_err(|e| format!("cannot write '{}': {e}", opts.out.display()))?;
    if let Some(path) = &opts.roundtrip_out {
        std::fs::write(path, &decoded_out)
            .map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
    }
    eprintln!(
        "tokenizer_dump: dumped {} prompt id lines (vocab={}, roundtrip={})",
        prompts.len(),
        tokenizer.vocab_size(),
        do_roundtrip
    );
    Ok(())
}

fn main() {
    let opts = match parse_args() {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("tokenizer_dump: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&opts) {
        eprintln!("tokenizer_dump: error: {e}");
        std::process::exit(1);
    }
}
