//! llama.cpp-compatible block quantization formats: Q4_0 and Q8_0.
//!
//! Block layouts (little-endian scale first):
//! - Q4_0: 32 values = 2-byte f16 scale + 16 bytes; low nibbles hold values 0..15, high
//!   nibbles hold values 16..31 (matching llama.cpp's `dequantize_row_q4_0`).
//! - Q8_0: 32 values = 2-byte f16 scale + 32 signed bytes.
#![forbid(unsafe_code)]

use crate::ops::matmul;

/// Number of values per quantization block.
pub const BLOCK_SIZE: usize = 32;
/// Byte length of one Q4_0 block.
pub const Q4_0_BLOCK_BYTES: usize = 18;
/// Byte length of one Q8_0 block.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Decode an IEEE-754 binary16 bit pattern to `f32` (no external crate).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        sign * mant as f32 * 2.0f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + mant as f32 / 1024.0) * 2.0f32.powi(exp - 15)
    }
}

/// Dequantize one 18-byte Q4_0 block into 32 `f32` values.
pub fn dequant_q4_0_block(block: &[u8]) -> Vec<f32> {
    assert_eq!(block.len(), Q4_0_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = vec![0.0f32; BLOCK_SIZE];
    for j in 0..16 {
        let byte = block[2 + j];
        out[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
        out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
    }
    out
}

/// Dequantize a concatenation of Q4_0 blocks.
pub fn dequant_q4_0(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % Q4_0_BLOCK_BYTES, 0);
    let mut out = Vec::with_capacity(bytes.len() / Q4_0_BLOCK_BYTES * BLOCK_SIZE);
    for block in bytes.chunks_exact(Q4_0_BLOCK_BYTES) {
        out.extend_from_slice(&dequant_q4_0_block(block));
    }
    out
}

/// Dequantize one 34-byte Q8_0 block into 32 `f32` values.
pub fn dequant_q8_0_block(block: &[u8]) -> Vec<f32> {
    assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    block[2..]
        .iter()
        .map(|&b| (b as i8) as f32 * d)
        .collect()
}

/// Dequantize a concatenation of Q8_0 blocks.
pub fn dequant_q8_0(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % Q8_0_BLOCK_BYTES, 0);
    let mut out = Vec::with_capacity(bytes.len() / Q8_0_BLOCK_BYTES * BLOCK_SIZE);
    for block in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        out.extend_from_slice(&dequant_q8_0_block(block));
    }
    out
}

/// Dequantized matmul: `a` (m x k) times a dequantized weight matrix (k x n).
pub fn dequant_matmul(
    a: &[f32],
    weight_dequantized: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    matmul(a, weight_dequantized, m, k, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_q4_0(scale: u16, bytes: [u8; 16]) -> Vec<u8> {
        let mut b = scale.to_le_bytes().to_vec();
        b.extend_from_slice(&bytes);
        b
    }

    #[test]
    fn f16_decodes_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3C01) - 1.0009765625).abs() < 1e-7); // mantissa bit matters
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn q4_0_nibble_layout_matches_llama_cpp() {
        // Every byte 0x98 -> low nibble 8 -> value 0; high nibble 9 -> value +1.
        let b = block_q4_0(0x3C00, [0x98; 16]);
        let out = dequant_q4_0_block(&b);
        assert_eq!(out.len(), 32);
        assert!(out[..16].iter().all(|v| *v == 0.0));
        assert!(out[16..].iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn q4_0_uses_low_nibbles_for_first_half() {
        // Low nibble 8 -> 0; high nibble 9 -> +1 (scale 0.5).
        let b = block_q4_0(0x3800, [0x98; 16]);
        let out = dequant_q4_0_block(&b);
        assert!(out[..16].iter().all(|v| *v == 0.0));
        assert!(out[16..].iter().all(|v| (*v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn q4_0_concatenated_blocks_decode_in_order() {
        let mut bytes = block_q4_0(0x3C00, [0x88; 16]);
        bytes.extend_from_slice(&block_q4_0(0x4000, [0x98; 16]));
        let out = dequant_q4_0(&bytes);
        assert_eq!(out.len(), 64);
        assert!(out[..32].iter().all(|v| *v == 0.0)); // 0x88 -> both nibbles are 8
        assert!(out[32..48].iter().all(|v| *v == 0.0));
        assert!(out[48..].iter().all(|v| (*v - 2.0).abs() < 1e-6));
    }

    #[test]
    fn q8_0_decodes_signed_values_with_scale() {
        let mut b = 0x3800u16.to_le_bytes().to_vec(); // scale 0.5
        b.extend_from_slice(&[1i8, -1i8, 2i8].map(|v| v as u8));
        b.extend_from_slice(&[0u8; 29]);
        let out = dequant_q8_0_block(&b);
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] + 0.5).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dequant_matmul_uses_row_major_layout() {
        let w = dequant_q4_0(&block_q4_0(0x3C00, [0x98; 16]));
        let a = [1.0, 0.0];
        // Slice four +1.0 weights from the high-nibble half as a 2x2 matrix.
        let c = dequant_matmul(&a, &w[16..20], 1, 2, 2);
        assert_eq!(c, vec![1.0, 1.0]);
    }
}
