//! Release-mode microbenchmarks with `harness = false` (stable Rust, no dependencies).
//! Writes measured values to `results/microbench.txt`. These are NOT the parity-vs-llama.cpp
//! headline benchmark; that arrives in build burst 3.

use std::time::Instant;
use tiny_infer::{ops, quant, simd};

fn main() {
    let mut report = String::new();
    report.push_str("# tiny-infer microbenchmarks (build bursts 1-2)\n\n");
    report.push_str("Method: std::time::Instant, release profile, single process, synthetic inputs.\n");
    report.push_str("Not the headline parity benchmark; see ADR for the measurement plan.\n\n");

    // matmul: 128 x 128 by 128 x 128
    let (m, k, n) = (128usize, 128usize, 128usize);
    let a = vec![0.01f32; m * k];
    let b = vec![0.02f32; k * n];
    let iters = 50u32;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = ops::matmul(&a, &b, m, k, n);
    }
    let ns = start.elapsed().as_nanos() as f64 / iters as f64;
    report.push_str(&format!(
        "- matmul_{m}x{k}x{n}: {ns:.1} ns/iter ({iters} iterations)\n"
    ));

    // Same shape through the SIMD kernel (backend reported for reproducibility).
    let start = Instant::now();
    for _ in 0..iters {
        let _ = simd::matmul_simd(&a, &b, m, k, n);
    }
    let simd_ns = start.elapsed().as_nanos() as f64 / iters as f64;
    report.push_str(&format!(
        "- matmul_simd_{m}x{k}x{n} ({}): {simd_ns:.1} ns/iter ({iters} iterations)\n",
        simd::simd_backend()
    ));

    // Decoder-shaped matvec: [out, in] x [in], 896x896 (Qwen2.5-0.5B hidden size).
    let (out, inn) = (896usize, 896usize);
    let w: Vec<f32> = (0..out * inn).map(|v| (v % 97) as f32 * 0.001).collect();
    let x: Vec<f32> = (0..inn).map(|v| (v % 31) as f32 * 0.002).collect();
    let start = Instant::now();
    for _ in 0..iters {
        let _ = simd::matvec_transposed_simd(&w, &x);
    }
    let mv_ns = start.elapsed().as_nanos() as f64 / iters as f64;
    report.push_str(&format!(
        "- matvec_transposed_simd_{out}x{inn} ({}): {mv_ns:.1} ns/iter ({iters} iterations)\n",
        simd::simd_backend()
    ));

    // Q4_0 dequant: 4096 blocks = 131072 f32 values
    let mut block = vec![0u8; quant::Q4_0_BLOCK_BYTES];
    block[0] = 0x00;
    block[1] = 0x3C; // f16 scale 1.0
    for i in 0..16 {
        block[2 + i] = 0x98;
    }
    let blocks = block.repeat(4096);
    let start = Instant::now();
    for _ in 0..iters {
        let _ = quant::dequant_q4_0(&blocks);
    }
    let ns = start.elapsed().as_nanos() as f64 / iters as f64;
    report.push_str(&format!(
        "- dequant_q4_0_131072_values: {ns:.1} ns/iter ({iters} iterations)\n"
    ));

    // RoPE: 4 heads x 64 dims = 256 floats
    let x = vec![0.5f32; 256];
    let start = Instant::now();
    for _ in 0..iters {
        let mut y = x.clone();
        ops::rope(&mut y, 4, 64, 1, 10_000.0);
    }
    let ns = start.elapsed().as_nanos() as f64 / iters as f64;
    report.push_str(&format!("- rope_4x64: {ns:.1} ns/iter ({iters} iterations)\n"));

    std::fs::create_dir_all("results").expect("create results/");
    std::fs::write("results/microbench.txt", &report).expect("write results/microbench.txt");
    print!("{report}");
}
