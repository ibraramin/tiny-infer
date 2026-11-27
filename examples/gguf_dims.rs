//! Diagnostic: print GGUF tensor names, dtypes and dims (burst-3 layout audit).
//! Usage: cargo run --release --example gguf_dims -- --model <file> [--limit N]
#![forbid(unsafe_code)]

use tiny_infer::gguf::Gguf;

fn main() {
    let mut args = std::env::args_os().skip(1).map(|s| s.to_string_lossy().into_owned());
    let mut model = None;
    let mut limit = usize::MAX;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--limit" => limit = args.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            _ => {}
        }
    }
    let path = model.expect("--model is required");
    let bytes = std::fs::read(&path).expect("read model");
    let g = Gguf::parse(&bytes).expect("parse gguf");
    let mut names = g.tensor_names();
    names.sort();
    println!("tensor_count={} names={}", g.tensor_count(), names.len());
    for name in names.iter().take(limit) {
        let t = g.tensor(name).expect("tensor");
        println!("{name:<48} dtype={:?} dims={:?}", t.dtype(), t.dims());
    }
}
