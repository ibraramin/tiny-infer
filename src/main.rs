//! `tiny-infer` command line and SSE server entry point.
//!
//! Argument parsing is hand-written (no external crates). A model is always
//! loaded from a local GGUF file; nothing is downloaded or embedded here.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tiny_infer::gguf::Gguf;
use tiny_infer::kv_cache::KvCache;
use tiny_infer::model::{Config, GgufTensorSource, Model};
use tiny_infer::sampling::{sample, Rng};
use tiny_infer::server::{self, GenerateRequest};
use tiny_infer::tokenizer::Tokenizer;

struct Options {
    model: Option<String>,
    prompt: String,
    max_tokens: usize,
    port: Option<u16>,
    temperature: f32,
    top_p: f32,
    seed: u64,
    help: bool,
}

fn usage() -> &'static str {
    "\
Usage: tiny-infer --model <path> [options]

Options:
  --model <path>       local GGUF file (required)
  --prompt <text>      prompt text (default: empty)
  --max-tokens N       tokens to generate (default: 64)
  --port N             start the HTTP/SSE server on 127.0.0.1:N
  --temperature F      sampling temperature (default: 0.8)
  --top-p F            nucleus probability (default: 0.9)
  --seed N             RNG seed (default: 42)
  --help               show this message"
}

/// Parse arguments as lossy strings so non-UTF-8 argv can never panic.
fn parse_args() -> Result<Options, String> {
    let mut opts = Options {
        model: None,
        prompt: String::new(),
        max_tokens: 64,
        port: None,
        temperature: 0.8,
        top_p: 0.9,
        seed: 42,
        help: false,
    };
    let mut args = std::env::args_os().skip(1).map(|s| s.to_string_lossy().into_owned());
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match arg.as_str() {
            "--model" => opts.model = Some(value("--model")?),
            "--prompt" => opts.prompt = value("--prompt")?,
            "--max-tokens" => {
                let raw = value("--max-tokens")?;
                opts.max_tokens = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens '{raw}': {e}"))?;
            }
            "--port" => {
                let raw = value("--port")?;
                opts.port = Some(
                    raw.parse::<u16>()
                        .map_err(|e| format!("invalid --port '{raw}': {e}"))?,
                );
            }
            "--temperature" => {
                let raw = value("--temperature")?;
                opts.temperature = raw
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --temperature '{raw}': {e}"))?;
            }
            "--top-p" => {
                let raw = value("--top-p")?;
                opts.top_p = raw
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --top-p '{raw}': {e}"))?;
            }
            "--seed" => {
                let raw = value("--seed")?;
                opts.seed = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed '{raw}': {e}"))?;
            }
            "--help" | "-h" => opts.help = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

fn validate_sampling(opts: &Options) -> Result<(), String> {
    if !opts.temperature.is_finite() || opts.temperature <= 0.0 {
        return Err("--temperature must be a finite number greater than 0".to_string());
    }
    if !opts.top_p.is_finite() || opts.top_p <= 0.0 || opts.top_p > 1.0 {
        return Err("--top-p must be a finite number in (0, 1]".to_string());
    }
    Ok(())
}

fn run(opts: &Options) -> Result<(), String> {
    let path = opts
        .model
        .as_deref()
        .ok_or_else(|| "--model <path> is required".to_string())?;
    validate_sampling(opts)?;

    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read model file '{path}': {e}"))?;
    if bytes.is_empty() {
        return Err(format!("model file '{path}' is empty"));
    }
    let gguf = Gguf::parse(&bytes)
        .map_err(|e| format!("failed to parse GGUF model '{path}': {e}"))?;
    let config = Config::from_gguf(&gguf)?;
    let layers = config.n_layers;
    let kv_heads = config.n_kv_heads;
    let head_dim = config.head_dim;
    let source = GgufTensorSource { g: &gguf };
    let model = Model::from_source(&source, config)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;

    if let Some(port) = opts.port {
        let model = Arc::new(model);
        let tokenizer = Arc::new(tokenizer);
        let addr = format!("127.0.0.1:{port}");
        eprintln!("tiny-infer: serving SSE on http://{addr}/generate");
        server::serve(&addr, move |req, emit| {
            let m = Arc::clone(&model);
            let t = Arc::clone(&tokenizer);
            stream_generation(m.as_ref(), t.as_ref(), layers, kv_heads, head_dim, req, emit)
        })
    } else {
        // GGUF token ids are the model's embedding indices; the adapter remaps
        // them to/from byte-bpe's internal ids instead of assuming they coincide.
        let prompt = tokenizer
            .encode_gguf(&opts.prompt)
            .map_err(|e| format!("tokenizer encode failed: {e}"))?;
        let token_ids = model.generate(
            &prompt,
            opts.max_tokens,
            opts.temperature,
            opts.top_p,
            opts.seed,
        );
        println!("token ids: {:?}", token_ids);
        let text = tokenizer
            .decode_gguf(&token_ids)
            .map_err(|e| format!("tokenizer decode failed: {e}"))?;
        println!("text: {text}");
        Ok(())
    }
}

/// Prefill the prompt once, then sample/decode `max_tokens` ids, emitting each id.
fn stream_generation(
    model: &Model,
    tokenizer: &Tokenizer,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    req: GenerateRequest,
    emit: &mut dyn FnMut(u32),
) -> Result<(), String> {
    let tokens = tokenizer
        .encode_gguf(&req.prompt)
        .map_err(|e| format!("tokenizer encode failed: {e}"))?;
    let mut caches: Vec<KvCache> = (0..layers)
        .map(|_| KvCache::new(kv_heads, head_dim))
        .collect();

    // Match `Model::generate`: an empty prompt is conditioned on an implicit BOS id 0.
    let (mut logits, mut pos) = if tokens.is_empty() {
        (model.forward(0, 0, &mut caches), 1)
    } else {
        (model.prefill(&tokens, &mut caches), tokens.len())
    };

    let temperature = if req.temperature.is_finite() && req.temperature > 0.0 {
        req.temperature
    } else {
        1e-6
    };
    let top_p = if req.top_p.is_finite() && req.top_p > 0.0 && req.top_p <= 1.0 {
        req.top_p
    } else {
        1.0
    };
    let mut rng = Rng::new(req.seed);

    for _ in 0..req.max_tokens {
        if logits.is_empty() {
            return Err("model returned no logits".to_string());
        }
        let idx = sample(&logits, temperature, top_p, &mut rng);
        let token = u32::try_from(idx)
            .map_err(|_| format!("sampled token {idx} does not fit in u32"))?;
        emit(token);
        logits = model.forward(token, pos, &mut caches);
        pos += 1;
    }
    Ok(())
}

fn main() {
    let opts = match parse_args() {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("tiny-infer: {e}");
            eprintln!("{}", usage());
            std::process::exit(2);
        }
    };
    if opts.help {
        println!("{}", usage());
        return;
    }
    if let Err(e) = run(&opts) {
        eprintln!("tiny-infer: error: {e}");
        std::process::exit(1);
    }
}
