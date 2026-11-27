//! Spec-faithful GGUF v3 reader over borrowed bytes.
//!
//! This module is intentionally dependency-free and safe: every malformed-input
//! path returns `Err(String)` rather than panicking. Tensor payloads are borrowed
//! from the input buffer; metadata is owned.

#![forbid(unsafe_code)]

use crate::quant::{
    dequant_q4_0, dequant_q8_0, f16_to_f32, BLOCK_SIZE, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
};

/// Magic prefix every GGUF file starts with.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Alignment used when a GGUF file does not specify `general.alignment`.
pub const DEFAULT_ALIGNMENT: usize = 32;

/// Tensor data types we understand. Unknown GGML type ids are preserved as
/// `Unsupported(id)` so they can be listed but not dequantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    KQuants,
    I8,
    I16,
    I32,
    I64,
    F64,
    Unsupported(u32),
}

/// A parsed GGUF v3 file. All tensor payloads borrow from the original buffer.
#[derive(Debug)]
pub struct Gguf<'a> {
    metadata: Vec<(String, MetaValue)>,
    tensors: Vec<Tensor<'a>>,
}

/// A view into one tensor's (already located) payload bytes.
#[derive(Debug)]
pub struct Tensor<'a> {
    name: String,
    dims: Vec<u64>,
    dtype: DType,
    data: &'a [u8],
}

/// Parsed metadata values. We retain exactly what the public accessors expose;
/// all other GGUF value types are still parsed (and their bytes consumed) but
/// only the string-array case is kept in full.
// All GGUF value types are parsed faithfully; several have no public accessor,
// but their payloads are still consumed so the cursor stays aligned.
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    StringArray(Vec<String>),
    /// A non-string array: parsed correctly, contents discarded.
    Array,
    U64(u64),
    I64(i64),
    F64(f64),
}

impl<'a> Gguf<'a> {
    /// Parse a GGUF v3 image from `bytes`. Any structural problem (bad magic,
    /// wrong version, truncation, invalid UTF-8, overflow, unsupported value
    /// type) is reported as an error string; this function never panics on
    /// malformed input.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);

        let magic = r.take(4, "magic")?;
        if magic != GGUF_MAGIC {
            return Err(format!(
                "GGUF: bad magic, expected {:?}, got {:?}",
                GGUF_MAGIC, magic
            ));
        }

        let version = r.u32()?;
        if version != 3 {
            return Err(format!(
                "GGUF: unsupported version {} (only version 3 is supported)",
                version
            ));
        }

        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;

        // Guard against absurd counts causing effectively unbounded loops.
        if kv_count > r.remaining() as u64 {
            return Err(format!(
                "GGUF: kv_count {} exceeds remaining bytes {}",
                kv_count,
                r.remaining()
            ));
        }
        let mut metadata = Vec::new();
        for _ in 0..kv_count {
            let key = r.string()?.to_string();
            let value = read_value(&mut r)?;
            metadata.push((key, value));
        }

        if tensor_count > r.remaining() as u64 {
            return Err(format!(
                "GGUF: tensor_count {} exceeds remaining bytes {}",
                tensor_count,
                r.remaining()
            ));
        }
        let mut infos: Vec<TensorInfo> = Vec::new();
        for _ in 0..tensor_count {
            let name = r.string()?.to_string();
            let n_dims = r.u32()?;
            if u64::from(n_dims) > r.remaining() as u64 / 8 {
                return Err(format!(
                    "GGUF: tensor {:?} declares {} dims but only {} bytes remain",
                    name,
                    n_dims,
                    r.remaining()
                ));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let dtype = dtype_from_u32(r.u32()?);
            let offset = r.u64()?;
            infos.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        // Tensor data starts at the next `alignment`-byte boundary after the
        // tensor-info section; every tensor offset is relative to that base.
        let alignment = alignment_from_metadata(&metadata)?;
        let data_base = align_up(r.pos(), alignment)?;

        let mut tensors = Vec::with_capacity(infos.len());
        for info in infos {
            let start = data_base
                .checked_add(usize::try_from(info.offset).map_err(|_| {
                    format!("GGUF: tensor {:?} offset {} is too large", info.name, info.offset)
                })?)
                .ok_or_else(|| format!("GGUF: tensor {:?} offset overflow", info.name))?;
            if start > bytes.len() {
                return Err(format!(
                    "GGUF: tensor {:?} starts at {} beyond buffer length {}",
                    info.name,
                    start,
                    bytes.len()
                ));
            }

            let n_elem = element_count(&info.dims)?;
            let data = match tensor_byte_len(n_elem, info.dtype) {
                Some(len) => {
                    let end = start.checked_add(len).ok_or_else(|| {
                        format!("GGUF: tensor {:?} byte length overflow", info.name)
                    })?;
                    if end > bytes.len() {
                        return Err(format!(
                            "GGUF: tensor {:?} truncated: need bytes [{}, {}) but buffer is {} bytes",
                            info.name,
                            start,
                            end,
                            bytes.len()
                        ));
                    }
                    &bytes[start..end]
                }
                None => {
                    // No size rule for this dtype (e.g. an unknown type id).
                    // Keep the rest of the buffer so the tensor is still
                    // listable; `dequantize` will reject the dtype.
                    &bytes[start..]
                }
            };

            tensors.push(Tensor {
                name: info.name,
                dims: info.dims,
                dtype: info.dtype,
                data,
            });
        }

        Ok(Gguf { metadata, tensors })
    }

    /// Look up a string-valued metadata entry.
    pub fn metadata_string(&self, key: &str) -> Option<&str> {
        self.find_meta(key).and_then(|v| match v {
            MetaValue::String(s) => Some(s.as_str()),
            _ => None,
        })
    }

    /// Look up a u32 metadata entry. Small unsigned values are widened.
    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.find_meta(key).and_then(|v| match v {
            MetaValue::U32(x) => Some(*x),
            MetaValue::U16(x) => Some(u32::from(*x)),
            MetaValue::U8(x) => Some(u32::from(*x)),
            _ => None,
        })
    }

    /// Look up a u64 metadata entry. Smaller unsigned values are widened.
    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.find_meta(key).and_then(|v| match v {
            MetaValue::U64(x) => Some(*x),
            MetaValue::U32(x) => Some(u64::from(*x)),
            MetaValue::U16(x) => Some(u64::from(*x)),
            MetaValue::U8(x) => Some(u64::from(*x)),
            _ => None,
        })
    }

    /// Look up an f32 metadata entry.
    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.find_meta(key).and_then(|v| match v {
            MetaValue::F32(x) => Some(*x),
            _ => None,
        })
    }

    /// Look up a string-array metadata entry.
    pub fn metadata_string_array(&self, key: &str) -> Option<&[String]> {
        self.find_meta(key).and_then(|v| match v {
            MetaValue::StringArray(xs) => Some(xs.as_slice()),
            _ => None,
        })
    }

    /// Return a view of the tensor named `name`, if present.
    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        self.tensors.iter().find(|t| t.name == name).map(|t| Tensor {
            name: t.name.clone(),
            dims: t.dims.clone(),
            dtype: t.dtype,
            data: t.data,
        })
    }

    /// Names of all tensors, in file order.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn find_meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

impl Tensor<'_> {
    /// Tensor name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tensor shape (one entry per dimension).
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Tensor data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Decode the payload into `f32` values. Returns `Err` for dtypes we cannot
    /// dequantize and for payloads whose length is not a whole number of blocks.
    pub fn dequantize(&self) -> Result<Vec<f32>, String> {
        match self.dtype {
            DType::F32 => {
                if self.data.len() % 4 != 0 {
                    return Err(format!(
                        "GGUF: tensor {:?} F32 payload length {} is not a multiple of 4",
                        self.name,
                        self.data.len()
                    ));
                }
                Ok(self
                    .data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            DType::F16 => {
                if self.data.len() % 2 != 0 {
                    return Err(format!(
                        "GGUF: tensor {:?} F16 payload length {} is not a multiple of 2",
                        self.name,
                        self.data.len()
                    ));
                }
                Ok(self
                    .data
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            DType::Q4_0 => {
                if self.data.len() % Q4_0_BLOCK_BYTES != 0 {
                    return Err(format!(
                        "GGUF: tensor {:?} Q4_0 payload length {} is not a multiple of {}",
                        self.name,
                        self.data.len(),
                        Q4_0_BLOCK_BYTES
                    ));
                }
                Ok(dequant_q4_0(self.data))
            }
            DType::Q8_0 => {
                if self.data.len() % Q8_0_BLOCK_BYTES != 0 {
                    return Err(format!(
                        "GGUF: tensor {:?} Q8_0 payload length {} is not a multiple of {}",
                        self.name,
                        self.data.len(),
                        Q8_0_BLOCK_BYTES
                    ));
                }
                Ok(dequant_q8_0(self.data))
            }
            other => Err(format!(
                "GGUF: cannot dequantize tensor {:?} with dtype {:?}",
                self.name, other
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    dtype: DType,
    offset: u64,
}

/// Little-endian cursor over borrowed bytes that never panics on short reads.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], String> {
        if n > self.remaining() {
            return Err(format!(
                "GGUF: truncated while reading {}: need {} bytes, have {}",
                what,
                n,
                self.remaining()
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1, "u8")?[0])
    }

    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2, "u16")?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4, "u32")?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8, "u64")?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// GGUF string: u64 LE byte length followed by that many UTF-8 bytes.
    fn string(&mut self) -> Result<&'a str, String> {
        let len = self.u64()?;
        let len = usize::try_from(len)
            .map_err(|_| format!("GGUF: string length {} does not fit usize", len))?;
        let raw = self.take(len, "string")?;
        std::str::from_utf8(raw).map_err(|e| format!("GGUF: invalid UTF-8 in string: {}", e))
    }
}

/// GGUF metadata value type ids.
const TYPE_U8: u32 = 0;
const TYPE_I8: u32 = 1;
const TYPE_U16: u32 = 2;
const TYPE_I16: u32 = 3;
const TYPE_U32: u32 = 4;
const TYPE_I32: u32 = 5;
const TYPE_F32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_U64: u32 = 10;
const TYPE_I64: u32 = 11;
const TYPE_F64: u32 = 12;

fn read_value(r: &mut Reader<'_>) -> Result<MetaValue, String> {
    let ty = r.u32()?;
    read_value_of_type(r, ty)
}

fn read_value_of_type(r: &mut Reader<'_>, ty: u32) -> Result<MetaValue, String> {
    match ty {
        TYPE_U8 => Ok(MetaValue::U8(r.u8()?)),
        TYPE_I8 => Ok(MetaValue::I8(r.i8()?)),
        TYPE_U16 => Ok(MetaValue::U16(r.u16()?)),
        TYPE_I16 => Ok(MetaValue::I16(r.i16()?)),
        TYPE_U32 => Ok(MetaValue::U32(r.u32()?)),
        TYPE_I32 => Ok(MetaValue::I32(r.i32()?)),
        TYPE_F32 => Ok(MetaValue::F32(r.f32()?)),
        TYPE_BOOL => Ok(MetaValue::Bool(r.u8()? != 0)),
        TYPE_STRING => Ok(MetaValue::String(r.string()?.to_string())),
        TYPE_ARRAY => read_array(r),
        TYPE_U64 => Ok(MetaValue::U64(r.u64()?)),
        TYPE_I64 => Ok(MetaValue::I64(r.i64()?)),
        TYPE_F64 => Ok(MetaValue::F64(r.f64()?)),
        other => Err(format!("GGUF: unknown metadata value type {}", other)),
    }
}

fn read_array(r: &mut Reader<'_>) -> Result<MetaValue, String> {
    let elem_type = r.u32()?;
    let count = r.u64()?;
    // Every element consumes at least one byte, so a larger count is malformed.
    if count > r.remaining() as u64 {
        return Err(format!(
            "GGUF: array count {} exceeds remaining bytes {}",
            count,
            r.remaining()
        ));
    }
    let count = count as usize;

    if elem_type == TYPE_STRING {
        let mut values = Vec::new();
        for _ in 0..count {
            values.push(r.string()?.to_string());
        }
        Ok(MetaValue::StringArray(values))
    } else {
        for _ in 0..count {
            read_value_of_type(r, elem_type)?;
        }
        Ok(MetaValue::Array)
    }
}

/// Map a GGML tensor type id to our `DType`.
fn dtype_from_u32(id: u32) -> DType {
    match id {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::Q4_0,
        3 => DType::Q4_1,
        4 => DType::Q5_0,
        5 => DType::Q5_1,
        6 => DType::Q8_0,
        7 => DType::Q8_1,
        10..=15 => DType::KQuants,
        16 => DType::I8,
        17 => DType::I16,
        18 => DType::I32,
        19 => DType::I64,
        20 => DType::F64,
        other => DType::Unsupported(other),
    }
}

/// Total element count = product of dims (an empty shape means one element).
fn element_count(dims: &[u64]) -> Result<u64, String> {
    let mut n = 1u64;
    for &d in dims {
        n = n
            .checked_mul(d)
            .ok_or_else(|| "GGUF: tensor element count overflow".to_string())?;
    }
    Ok(n)
}

/// Exact payload byte length for dtypes we can size, `None` otherwise.
fn tensor_byte_len(n_elem: u64, dtype: DType) -> Option<usize> {
    let len = match dtype {
        DType::F32 => n_elem.checked_mul(4)?,
        DType::F16 => n_elem.checked_mul(2)?,
        DType::Q4_0 => blocks(n_elem)?.checked_mul(Q4_0_BLOCK_BYTES as u64)?,
        DType::Q8_0 => blocks(n_elem)?.checked_mul(Q8_0_BLOCK_BYTES as u64)?,
        _ => return None,
    };
    usize::try_from(len).ok()
}

fn blocks(n_elem: u64) -> Option<u64> {
    n_elem
        .checked_add(BLOCK_SIZE as u64 - 1)?
        .checked_div(BLOCK_SIZE as u64)
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, String> {
    if alignment == 0 {
        return Ok(offset);
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| "GGUF: alignment overflow".to_string())
    }
}

fn alignment_from_metadata(metadata: &[(String, MetaValue)]) -> Result<usize, String> {
    let raw = metadata
        .iter()
        .rev()
        .find(|(k, _)| k == "general.alignment")
        .and_then(|(_, v)| match v {
            MetaValue::U64(x) => Some(*x),
            MetaValue::U32(x) => Some(u64::from(*x)),
            MetaValue::U16(x) => Some(u64::from(*x)),
            MetaValue::U8(x) => Some(u64::from(*x)),
            _ => None,
        })
        .unwrap_or(DEFAULT_ALIGNMENT as u64);

    if raw == 0 {
        return Err("GGUF: general.alignment must be greater than zero".to_string());
    }
    usize::try_from(raw)
        .map_err(|_| format!("GGUF: general.alignment {} does not fit usize", raw))
}

// ---------------------------------------------------------------------------
// Tests: tiny GGUF images synthesized entirely in memory.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequant_q4_0_block;

    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_string(buf: &mut Vec<u8>, s: &str) {
        push_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn pad_to_alignment(buf: &mut Vec<u8>, alignment: usize) {
        let pad = (alignment - (buf.len() % alignment)) % alignment;
        buf.extend(std::iter::repeat(0u8).take(pad));
    }

    /// Build a valid GGUF with string/u32/f32/string-array metadata and two
    /// tensors: one Q4_0 block (32 values) and one F16 pair (2 values).
    fn build_valid() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 2); // tensor_count
        push_u64(&mut b, 4); // kv_count

        // Metadata.
        push_string(&mut b, "general.name");
        push_u32(&mut b, 8); // string
        push_string(&mut b, "tiny-test");

        push_string(&mut b, "general.alignment");
        push_u32(&mut b, 4); // u32
        push_u32(&mut b, 32);

        push_string(&mut b, "test.float");
        push_u32(&mut b, 6); // f32
        b.extend_from_slice(&1.5f32.to_le_bytes());

        push_string(&mut b, "test.tags");
        push_u32(&mut b, 9); // array
        push_u32(&mut b, 8); // of string
        push_u64(&mut b, 2);
        push_string(&mut b, "a");
        push_string(&mut b, "b");

        // Tensor infos.
        push_string(&mut b, "q4");
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, 32); // dims[0]
        push_u32(&mut b, 2); // dtype Q4_0
        push_u64(&mut b, 0); // offset

        push_string(&mut b, "f16");
        push_u32(&mut b, 1);
        push_u64(&mut b, 2);
        push_u32(&mut b, 1); // dtype F16
        push_u64(&mut b, 18); // right after the Q4_0 block

        // Tensor data, aligned to the declared 32-byte boundary.
        pad_to_alignment(&mut b, DEFAULT_ALIGNMENT);
        push_u16(&mut b, 0x3C00); // Q4_0 scale = 1.0
        b.extend_from_slice(&[0x98u8; 16]); // low half 0, high half +1
        push_u16(&mut b, 0x3E00); // F16 1.5
        push_u16(&mut b, 0xC000); // F16 -2.0
        b
    }

    /// Valid header with a single tensor using an unknown dtype id.
    fn build_unsupported_dtype() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 1); // tensor_count
        push_u64(&mut b, 0); // kv_count -> default alignment
        push_string(&mut b, "mystery");
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, 4);
        push_u32(&mut b, 99); // unknown dtype
        push_u64(&mut b, 0);
        pad_to_alignment(&mut b, DEFAULT_ALIGNMENT);
        b.extend_from_slice(&[1u8, 2, 3, 4]);
        b
    }

    #[test]
    fn parses_metadata_accessors() {
        let buf = build_valid();
        let g = Gguf::parse(&buf).expect("valid GGUF should parse");

        assert_eq!(g.metadata_string("general.name"), Some("tiny-test"));
        assert_eq!(g.metadata_u32("general.alignment"), Some(32));
        assert_eq!(g.metadata_u64("general.alignment"), Some(32));
        assert_eq!(g.metadata_f32("test.float"), Some(1.5));
        assert_eq!(
            g.metadata_string_array("test.tags"),
            Some(&["a".to_string(), "b".to_string()][..])
        );

        // Missing keys and wrong types return None.
        assert_eq!(g.metadata_string("nope"), None);
        assert_eq!(g.metadata_u32("general.name"), None);
    }

    #[test]
    fn parses_tensor_infos_and_names() {
        let buf = build_valid();
        let g = Gguf::parse(&buf).expect("valid GGUF should parse");

        assert_eq!(g.tensor_count(), 2);
        assert_eq!(g.tensor_names(), vec!["q4", "f16"]);

        let q4 = g.tensor("q4").expect("q4 tensor present");
        assert_eq!(q4.name(), "q4");
        assert_eq!(q4.dims(), &[32]);
        assert_eq!(q4.dtype(), DType::Q4_0);

        let f16 = g.tensor("f16").expect("f16 tensor present");
        assert_eq!(f16.name(), "f16");
        assert_eq!(f16.dims(), &[2]);
        assert_eq!(f16.dtype(), DType::F16);

        assert!(g.tensor("missing").is_none());
    }

    #[test]
    fn dequantizes_q4_0_using_quant_helper() {
        let buf = build_valid();
        let g = Gguf::parse(&buf).expect("valid GGUF should parse");
        let q4 = g.tensor("q4").unwrap();

        let mut block = 0x3C00u16.to_le_bytes().to_vec();
        block.extend_from_slice(&[0x98u8; 16]);
        let expected = dequant_q4_0_block(&block);

        assert_eq!(q4.dequantize().unwrap(), expected);
    }

    #[test]
    fn dequantizes_f16_using_manual_conversion() {
        let buf = build_valid();
        let g = Gguf::parse(&buf).expect("valid GGUF should parse");
        let f16 = g.tensor("f16").unwrap();

        let expected = vec![f16_to_f32(0x3E00), f16_to_f32(0xC000)];
        let got = f16.dequantize().unwrap();
        assert_eq!(got.len(), 2);
        assert!((got[0] - expected[0]).abs() < 1e-6);
        assert!((got[1] - expected[1]).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut buf = build_valid();
        buf[0] = b'X';
        let err = Gguf::parse(&buf).unwrap_err();
        assert!(err.contains("magic"), "expected magic error, got: {}", err);
    }

    #[test]
    fn rejects_wrong_version() {
        let mut buf = build_valid();
        buf[4] = 2; // version bytes are LE at offset 4
        let err = Gguf::parse(&buf).unwrap_err();
        assert!(err.contains("version"), "expected version error, got: {}", err);
    }

    #[test]
    fn rejects_truncated_buffer() {
        let buf = build_valid();
        // Truncated header.
        assert!(Gguf::parse(&buf[..2]).is_err());
        // Truncated tensor payload (drop the final F16 byte).
        let truncated = &buf[..buf.len() - 1];
        let err = Gguf::parse(truncated).unwrap_err();
        assert!(err.contains("truncated"), "expected truncation error, got: {}", err);
    }

    #[test]
    fn unsupported_dtype_parses_but_dequantize_errors() {
        let buf = build_unsupported_dtype();
        let g = Gguf::parse(&buf).expect("unknown dtype must not break parsing");
        let t = g.tensor("mystery").expect("mystery tensor present");
        assert_eq!(t.dtype(), DType::Unsupported(99));
        let err = t.dequantize().unwrap_err();
        assert!(
            err.contains("dequantize"),
            "expected dequantize error, got: {}",
            err
        );
    }
}
