//! GGUF-backed tokenizer adapter around the Phase-2 `byte-bpe` crate.
//!
//! `byte-bpe` fixes ids `0..=255` to the single bytes they represent and gives
//! merge rule `r` the id `256 + r`. Real GGUF token tables do not follow that
//! layout (Qwen2.5 uses ids `0..=255` for ordinary unicode tokens and stores
//! `<0xHH>` fallbacks elsewhere). This module therefore keeps `byte-bpe` in
//! charge of all BPE work and only translates the vocabulary and ids:
//!
//! 1. ids `0..=255` are the byte alphabet;
//! 2. each GGUF merge rule `r` is applied in order, appending its result at
//!    internal id `256 + r` (the position `byte-bpe` requires, so its loader's
//!    `vocab[256 + r] == vocab[left] ++ vocab[right]` check holds by construction);
//! 3. any remaining distinct GGUF token byte strings are appended after the
//!    merge results, in GGUF id order;
//! 4. `gguf_to_bpe` / `bpe_to_gguf` let callers work in either id space.
//!
//! `<0xHH>` pieces denote a single raw byte. Every other string is decoded
//! through the inverse of the GPT-2 `bytes_to_unicode` alphabet: printable ASCII
//! and Latin-1 code points map back to their byte values, code points `U+0100..`
//! added by that mapping map back to the control bytes they represent, and any
//! other code point contributes its UTF-8 bytes. This matches Qwen2.5 byte-alphabet
//! tokens such as `Ġ` (which denotes byte `0x20`). No BPE logic is duplicated here.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Translation tables for a GGUF-loaded vocabulary. `None` means the pure
/// `byte_bpe::Tokenizer::train` path, where both mappings are the identity.
#[derive(Debug)]
struct IdMaps {
    gguf_to_bpe: Vec<u32>,
    bpe_to_gguf: HashMap<u32, u32>,
}

/// Thin adapter that owns a `byte-bpe` tokenizer plus optional GGUF id maps.
#[derive(Debug)]
pub struct Tokenizer {
    inner: byte_bpe::Tokenizer,
    maps: Option<IdMaps>,
}

impl Tokenizer {
    /// Train via the shared `byte-bpe` implementation (no GGUF id translation).
    pub fn train(corpus: &[u8], vocab_size: usize) -> Self {
        Self {
            inner: byte_bpe::Tokenizer::train(corpus, vocab_size),
            maps: None,
        }
    }

    /// Build a tokenizer from the standard GGUF tokenizer metadata arrays.
    pub fn from_gguf(g: &crate::gguf::Gguf<'_>) -> Result<Self, String> {
        const TOKENS: &str = "tokenizer.ggml.tokens";
        const MERGES: &str = "tokenizer.ggml.merges";
        const VOCAB_SIZE: &str = "tokenizer.ggml.vocab_size";

        let tokens = g
            .metadata_string_array(TOKENS)
            .ok_or_else(|| format!("missing GGUF string array {TOKENS:?}"))?;
        let merges = g
            .metadata_string_array(MERGES)
            .ok_or_else(|| format!("missing GGUF string array {MERGES:?}"))?;

        if let Some(declared) = g.metadata_u32(VOCAB_SIZE) {
            if declared as usize != tokens.len() {
                return Err(format!(
                    "{VOCAB_SIZE} is {declared} but {TOKENS} has {} entries",
                    tokens.len()
                ));
            }
        }

        Self::from_arrays(tokens, merges)
    }

    /// Translate GGUF ids into the tokenizer's internal `byte-bpe` ids.
    /// Identity on the train path. Unknown ids are errors, never guesses.
    pub fn from_gguf_ids(&self, gguf_ids: &[u32]) -> Result<Vec<u32>, String> {
        match &self.maps {
            None => Ok(gguf_ids.to_vec()),
            Some(maps) => gguf_ids
                .iter()
                .map(|&id| {
                    maps.gguf_to_bpe.get(id as usize).copied().ok_or_else(|| {
                        format!(
                            "GGUF token id {id} is outside the vocabulary ({} tokens)",
                            maps.gguf_to_bpe.len()
                        )
                    })
                })
                .collect(),
        }
    }

    /// Translate internal `byte-bpe` ids back into GGUF ids.
    /// Identity on the train path. Ids with no GGUF token are errors.
    pub fn to_gguf_ids(&self, bpe_ids: &[u32]) -> Result<Vec<u32>, String> {
        match &self.maps {
            None => Ok(bpe_ids.to_vec()),
            Some(maps) => bpe_ids
                .iter()
                .map(|&id| {
                    maps.bpe_to_gguf.get(&id).copied().ok_or_else(|| {
                        format!("internal token id {id} has no corresponding GGUF token")
                    })
                })
                .collect(),
        }
    }

    /// Encode text and return GGUF token ids.
    pub fn encode_gguf(&self, text: &str) -> Result<Vec<u32>, String> {
        self.to_gguf_ids(&self.encode(text))
    }

    /// Decode GGUF token ids into text.
    pub fn decode_gguf(&self, gguf_ids: &[u32]) -> Result<String, String> {
        let bpe_ids = self.from_gguf_ids(gguf_ids)?;
        self.decode(&bpe_ids)
    }

    /// True when internal id == GGUF id for every token (always true for a
    /// tokenizer produced by [`Tokenizer::train`]).
    pub fn is_gguf_aligned(&self) -> bool {
        match &self.maps {
            None => true,
            Some(maps) => maps
                .gguf_to_bpe
                .iter()
                .enumerate()
                .all(|(gguf_id, &bpe_id)| gguf_id as u32 == bpe_id),
        }
    }

    /// Translate GGUF arrays into `byte-bpe`'s plain-text format and load it.
    fn from_arrays(tokens: &[String], merges: &[String]) -> Result<Self, String> {
        // byte-bpe's fixed byte alphabet: id N is the single byte N.
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
        let mut raw_to_bpe: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab.len() + tokens.len());
        for (id, bytes) in vocab.iter().enumerate() {
            raw_to_bpe.insert(bytes.clone(), id as u32);
        }

        // Decode each GGUF token once. The same decoder is used for merge pieces
        // below so a piece and the token it names resolve to identical bytes.
        let token_raw: Vec<Vec<u8>> = tokens.iter().map(|token| token_bytes(token)).collect();

        // Reconstruct the vocabulary in MERGE order, not GGUF id order.
        // `byte_bpe::Tokenizer::from_file` checks, for every merge rank r, that
        // vocab[256 + r] == vocab[left] ++ vocab[right]. Placing each merge
        // result at exactly 256 + r makes that invariant hold by construction,
        // regardless of how the GGUF token table happens to be ordered.
        let mut merge_lines: Vec<String> = Vec::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let mut pieces = merge.split_whitespace();
            let left = pieces
                .next()
                .ok_or_else(|| format!("empty merge rule: {merge:?}"))?;
            let right = pieces
                .next()
                .ok_or_else(|| format!("merge rule needs two pieces: {merge:?}"))?;
            if pieces.next().is_some() {
                return Err(format!("merge rule must have exactly two pieces: {merge:?}"));
            }

            let left_bytes = token_bytes(left);
            let right_bytes = token_bytes(right);
            let left_id = *raw_to_bpe.get(&left_bytes).ok_or_else(|| {
                format!(
                    "unknown merge piece {left:?} in rule {merge:?} (parents must be byte tokens or earlier merge results)"
                )
            })?;
            let right_id = *raw_to_bpe.get(&right_bytes).ok_or_else(|| {
                format!(
                    "unknown merge piece {right:?} in rule {merge:?} (parents must be byte tokens or earlier merge results)"
                )
            })?;

            let new_id = 256usize + rank;
            if vocab.len() != new_id {
                return Err(format!(
                    "cannot place merge {rank} at id {new_id}: vocabulary has {} entries",
                    vocab.len()
                ));
            }
            let mut new_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            new_bytes.extend_from_slice(&left_bytes);
            new_bytes.extend_from_slice(&right_bytes);
            vocab.push(new_bytes.clone());
            // A repeated merge result keeps its first (lowest) internal id; the
            // newly appended slot still holds the bytes the invariant requires.
            raw_to_bpe.entry(new_bytes).or_insert(new_id as u32);
            merge_lines.push(format!("{left_id} {right_id}"));
        }

        // Append GGUF tokens that are neither byte-alphabet entries nor merge
        // results, in GGUF id order, after every merge result.
        for bytes in &token_raw {
            if !raw_to_bpe.contains_key(bytes) {
                let appended = vocab.len() as u32;
                vocab.push(bytes.clone());
                raw_to_bpe.insert(bytes.clone(), appended);
            }
        }

        // Build both id maps from the raw byte strings. Distinct GGUF ids may
        // legitimately share bytes (e.g. a byte-fallback `<0x61>` and a plain
        // `a`); the reverse map keeps the first occurrence. An actual
        // inconsistency -- two GGUF ids claiming one internal id with different
        // bytes -- is rejected with a descriptive error.
        let mut gguf_to_bpe = Vec::with_capacity(tokens.len());
        let mut bpe_to_gguf = HashMap::with_capacity(tokens.len());
        for (gguf_id, bytes) in token_raw.iter().enumerate() {
            let bpe_id = *raw_to_bpe.get(bytes).ok_or_else(|| {
                format!("GGUF token id {gguf_id} ({:?}) has no internal vocabulary entry", tokens[gguf_id])
            })?;
            gguf_to_bpe.push(bpe_id);
            match bpe_to_gguf.get(&bpe_id) {
                Some(&first) => {
                    if token_raw[first as usize] != *bytes {
                        return Err(format!(
                            "inconsistent GGUF token ids {first} and {gguf_id}: both map to internal id {bpe_id} but have different bytes"
                        ));
                    }
                }
                None => {
                    bpe_to_gguf.insert(bpe_id, gguf_id as u32);
                }
            }
        }

        let mut text = format!("{}\n", vocab.len());
        for bytes in &vocab {
            text.push_str(&hex_encode(bytes));
            text.push('\n');
        }
        for line in &merge_lines {
            text.push_str(line);
            text.push('\n');
        }

        let path = fresh_temp_path();
        let loaded = (|| {
            fs::write(&path, text).map_err(|e| {
                format!("failed to write temp tokenizer file {}: {e}", path.display())
            })?;
            byte_bpe::Tokenizer::from_file(&path)
                .map_err(|e| format!("invalid GGUF tokenizer metadata: {e}"))
        })();
        // Clean up on every path, including a failed `from_file`.
        if let Err(e) = fs::remove_file(&path) {
            if loaded.is_ok() {
                return Err(format!(
                    "failed to remove temp tokenizer file {}: {e}",
                    path.display()
                ));
            }
        }
        let inner = loaded?;
        Ok(Self {
            inner,
            maps: Some(IdMaps {
                gguf_to_bpe,
                bpe_to_gguf,
            }),
        })
    }

    /// Encode UTF-8 text into internal `byte-bpe` ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text.as_bytes())
    }

    /// Decode internal `byte-bpe` ids into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let bytes = self.inner.decode(ids)?;
        String::from_utf8(bytes).map_err(|e| format!("tokenizer produced invalid UTF-8: {e}"))
    }

    /// Number of tokens in the internal vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

fn fresh_temp_path() -> PathBuf {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!(
        "tiny-infer-tokenizer-{}-{sequence}.bpe",
        std::process::id()
    ));
    path
}

/// `<0xHH>` (case-insensitive hex, exactly two digits) denotes one raw byte.
///
/// Any other piece is decoded through the inverse of the GPT-2
/// `bytes_to_unicode` alphabet (which Qwen2.5 GGUFs use): code points in the
/// printable ASCII / Latin-1 ranges map back to the byte they stand for, the
/// `U+0100..` code points added by that mapping map back to the control bytes
/// they were invented for, and everything else contributes its UTF-8 bytes.
fn token_bytes(piece: &str) -> Vec<u8> {
    if let Some(byte) = byte_tag(piece) {
        return vec![byte];
    }
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        match inverse_bytes_to_unicode(ch as u32) {
            Some(byte) => out.push(byte),
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out
}

/// Inverse of GPT-2's `bytes_to_unicode`.
///
/// `bs = 33..=126, 161..=172, 174..=255` (188 printable code points) and
/// `cs` is `bs` followed by `256 + n` for each of the 68 missing bytes in
/// increasing order: `0..=32`, `127..=160`, `173`. The mapping is
/// `char(cs[i]) -> bs[i] as u8`; a code point outside `cs` has no inverse.
fn inverse_bytes_to_unicode(code_point: u32) -> Option<u8> {
    match code_point {
        33..=126 | 161..=172 | 174..=255 => Some(code_point as u8),
        // n = 0..=32 -> missing bytes 0..=32.
        256..=288 => Some((code_point - 256) as u8),
        // n = 33..=66 -> missing bytes 127..=160.
        289..=322 => Some((code_point - 256 - 33 + 127) as u8),
        // n = 67 -> the remaining missing byte, 173.
        323 => Some(173),
        _ => None,
    }
}

fn byte_tag(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || bytes[0] != b'<' || bytes[5] != b'>' {
        return None;
    }
    if bytes[1] != b'0' || (bytes[2] != b'x' && bytes[2] != b'X') {
        return None;
    }
    let high = hex_value(bytes[3])?;
    let low = hex_value(bytes[4])?;
    Some((high << 4) | low)
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_encode_decode_round_trip() {
        let tokenizer = Tokenizer::train(b"the fox jumps", 300);
        let ids = tokenizer.encode("the fox jumps");
        assert_eq!(tokenizer.decode(&ids).unwrap(), "the fox jumps");
        assert!(tokenizer.vocab_size() >= 256);
        assert!(tokenizer.is_gguf_aligned());
        assert_eq!(tokenizer.from_gguf_ids(&[0, 1, 2]).unwrap(), vec![0, 1, 2]);
        assert_eq!(tokenizer.to_gguf_ids(&[0, 1, 2]).unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn from_gguf_byte_prefix_vocabulary() {
        // GGUF token ids 0..=255 are the byte alphabet; id 256 is the merge of
        // "a" (97) and "b" (98), exactly what byte_bpe expects at id 256.
        let mut tokens: Vec<String> = (0..=255u8).map(|b| format!("<0x{b:02x}>")).collect();
        tokens.push("ab".to_string());
        let merges = vec!["a b".to_string()];
        let bytes = gguf_bytes(&tokens, &merges, 257);
        let gguf = crate::gguf::Gguf::parse(&bytes).expect("synthetic GGUF must load");

        let tokenizer = Tokenizer::from_gguf(&gguf).expect("byte-prefix vocab must load");
        assert_eq!(tokenizer.vocab_size(), 257);
        assert_eq!(tokenizer.encode("ab"), vec![256]);
        assert_eq!(tokenizer.decode(&[256]).unwrap(), "ab");
        assert!(tokenizer.is_gguf_aligned());
    }

    #[test]
    fn from_gguf_misaligned_qwen_style_ids() {
        // Qwen-style layout: normal unicode tokens at ids 0, 1, byte fallbacks
        // later. "ab" is GGUF id 4 but internal byte_bpe id 256.
        let tokens: Vec<String> = vec![
            "!".to_string(),
            "\"".to_string(),
            "<0x61>".to_string(),
            "<0x62>".to_string(),
            "ab".to_string(),
        ];
        let merges = vec!["a b".to_string()];
        let bytes = gguf_bytes(&tokens, &merges, 5);
        let gguf = crate::gguf::Gguf::parse(&bytes).expect("synthetic GGUF must load");

        let tokenizer = Tokenizer::from_gguf(&gguf).expect("Qwen-style vocab must load");
        let ab_gguf_id = 4u32;
        assert_ne!(ab_gguf_id, 256);
        assert!(tokenizer.vocab_size() >= 257);
        assert!(!tokenizer.is_gguf_aligned());
        assert_eq!(tokenizer.from_gguf_ids(&[ab_gguf_id]).unwrap(), vec![256]);
        assert_eq!(tokenizer.to_gguf_ids(&[256]).unwrap(), vec![ab_gguf_id]);
        assert_eq!(tokenizer.encode_gguf("ab").unwrap(), vec![ab_gguf_id]);
        assert_eq!(tokenizer.decode_gguf(&[ab_gguf_id]).unwrap(), "ab");
    }

    #[test]
    fn from_gguf_token_table_not_in_merge_order() {
        // Falsification: "ab" is GGUF id 3, but a two-byte token ("!x") comes
        // earlier in the table. Appending tokens in GGUF-id order would put
        // "!x" at internal id 256 and make byte_bpe's from_file reject merge
        // "a b". Reconstructing in merge order must succeed instead.
        let tokens: Vec<String> = vec![
            "z".to_string(),
            "!x".to_string(),
            "b".to_string(),
            "ab".to_string(),
        ];
        let merges = vec!["a b".to_string()];
        let bytes = gguf_bytes(&tokens, &merges, tokens.len() as u32);
        let gguf = crate::gguf::Gguf::parse(&bytes).expect("synthetic GGUF must load");

        let tokenizer = Tokenizer::from_gguf(&gguf).expect("misordered table must still load");
        assert!(tokenizer.vocab_size() >= 257);
        assert_eq!(tokenizer.encode_gguf("ab").unwrap(), vec![3]);
        assert_eq!(tokenizer.decode_gguf(&[3]).unwrap(), "ab");
        // "!x" occupies an id after every merge result, not at id 256.
        assert_eq!(tokenizer.from_gguf_ids(&[1]).unwrap(), vec![257]);
    }

    #[test]
    fn from_gguf_decodes_qwen_byte_alphabet() {
        // Qwen2.5 writes byte-alphabet tokens as multi-byte UTF-8 strings:
        // U+0120 (Ġ) denotes raw byte 0x20 (space), not its UTF-8 encoding.
        assert_eq!(token_bytes("Ġ"), vec![0x20]);
        assert_eq!(inverse_bytes_to_unicode(0x100), Some(0x00));
        assert_eq!(inverse_bytes_to_unicode(0x143), Some(173));
        assert_eq!(inverse_bytes_to_unicode('😊' as u32), None);
        assert_eq!(token_bytes("😊"), "😊".as_bytes().to_vec());

        let tokens: Vec<String> = vec!["Ġ".to_string(), "a".to_string(), "Ġa".to_string()];
        let merges = vec!["Ġ a".to_string()];
        let bytes = gguf_bytes(&tokens, &merges, tokens.len() as u32);
        let gguf = crate::gguf::Gguf::parse(&bytes).expect("synthetic GGUF must load");

        let tokenizer = Tokenizer::from_gguf(&gguf).expect("Qwen byte alphabet must load");
        assert!(tokenizer.vocab_size() >= 257);
        assert_eq!(tokenizer.decode_gguf(&[0]).unwrap(), " ");
        assert_eq!(tokenizer.encode_gguf(" a").unwrap(), vec![2]);
        assert_eq!(tokenizer.decode_gguf(&[2]).unwrap(), " a");
    }

    #[test]
    fn from_gguf_chained_merges() {
        // The second merge uses the first merge's result ("ab") as a parent.
        // Both results must land at ids 256 and 257 in merge order.
        let tokens: Vec<String> = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "abc".to_string(),
        ];
        let merges = vec!["a b".to_string(), "ab c".to_string()];
        let bytes = gguf_bytes(&tokens, &merges, tokens.len() as u32);
        let gguf = crate::gguf::Gguf::parse(&bytes).expect("synthetic GGUF must load");

        let tokenizer = Tokenizer::from_gguf(&gguf).expect("chained merges must load");
        assert_eq!(tokenizer.vocab_size(), 258);
        assert_eq!(tokenizer.from_gguf_ids(&[3]).unwrap(), vec![257]);
        assert_eq!(tokenizer.encode_gguf("abc").unwrap(), vec![3]);
        assert_eq!(tokenizer.decode_gguf(&[3]).unwrap(), "abc");
    }

    #[test]
    fn unknown_merge_piece_is_an_error() {
        let tokens = vec!["<0x61>".to_string(), "<0x62>".to_string()];
        let merges = vec!["a MISSING".to_string()];
        let err = Tokenizer::from_arrays(&tokens, &merges).unwrap_err();
        assert!(err.contains("unknown merge piece"), "unexpected error: {err}");
    }

    #[test]
    fn decode_out_of_range_id_is_an_error() {
        let tokenizer = Tokenizer::train(b"the fox jumps", 300);
        let bad_id = tokenizer.vocab_size() as u32 + 1;
        assert!(tokenizer.decode(&[bad_id]).is_err());
    }

    /// Build a minimal spec-shaped GGUF v3 image: header, one scalar KV, two
    /// string-array KVs and zero tensors. Kept local so no other module's
    /// helper is needed.
    fn gguf_bytes(tokens: &[String], merges: &[String], vocab_size: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // GGUF version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&3u64.to_le_bytes()); // metadata_kv_count

        // tokenizer.ggml.vocab_size: UINT32 (GGUF type 4).
        push_string(&mut bytes, "tokenizer.ggml.vocab_size");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&vocab_size.to_le_bytes());

        push_string_array(&mut bytes, "tokenizer.ggml.tokens", tokens);
        push_string_array(&mut bytes, "tokenizer.ggml.merges", merges);
        bytes
    }

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn push_string_array(out: &mut Vec<u8>, key: &str, values: &[String]) {
        push_string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&8u32.to_le_bytes()); // element STRING
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_string(out, value);
        }
    }
}
