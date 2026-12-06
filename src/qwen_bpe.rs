//! Qwen2 byte-level BPE, the same tokenizer the Strata coder pack loads
//! (`vocab.json` + `merges.txt`, pre-tokenizer `qwen35` from llama.cpp).
//!
//! The context-overflow guard used to weigh characters. On the live English
//! and code transcript that counted a prompt the model reported as ~106k
//! tokens (41% of 262144) as 288653, and the proxy rejected it. This counts
//! the same way Strata does.

use fancy_regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

const PRE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pieces longer than this are split before BPE. A merge cannot cross the cut,
/// so the count is a few tokens high, which is the safe direction for the guard.
const MAX_PIECE_CHARS: usize = 4096;

static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();

pub struct Tokenizer {
    pre: Regex,
    bytes: Vec<char>,
    ranks: HashMap<String, HashMap<String, u32>>,
}

impl Tokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let vocab_raw = fs::read_to_string(&vocab_path)
            .map_err(|e| format!("read {}: {e}", vocab_path.display()))?;
        let vocab: Value = serde_json::from_str(&vocab_raw)
            .map_err(|e| format!("parse {}: {e}", vocab_path.display()))?;
        let vocab = vocab
            .as_object()
            .ok_or_else(|| format!("{} is not a JSON object", vocab_path.display()))?;
        if vocab.len() < 256 {
            return Err(format!(
                "{} has {} entries, expected the Qwen2 vocab",
                vocab_path.display(),
                vocab.len()
            ));
        }
        let merges_raw = fs::read_to_string(&merges_path)
            .map_err(|e| format!("read {}: {e}", merges_path.display()))?;
        let mut ranks: HashMap<String, HashMap<String, u32>> = HashMap::new();
        let mut rank = 0u32;
        for line in merges_raw.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split(' ');
            let left = parts
                .next()
                .ok_or_else(|| format!("bad merge line in {}", merges_path.display()))?;
            let right = parts
                .next()
                .ok_or_else(|| format!("bad merge line in {}", merges_path.display()))?;
            if parts.next().is_some() {
                return Err(format!(
                    "merge line has more than two tokens in {}",
                    merges_path.display()
                ));
            }
            ranks
                .entry(left.to_string())
                .or_default()
                .insert(right.to_string(), rank);
            rank += 1;
        }
        if rank == 0 {
            return Err(format!("{} has no merges", merges_path.display()));
        }
        let pre = Regex::new(PRE_PATTERN).map_err(|e| format!("qwen pre-tokenizer: {e}"))?;
        Ok(Self {
            pre,
            bytes: bytes_to_unicode(),
            ranks,
        })
    }

    pub fn count(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let mut total = 0usize;
        let mut pos = 0usize;
        for found in self.pre.find_iter(text) {
            let m = match found {
                Ok(m) => m,
                Err(_) => break,
            };
            if m.start() > pos {
                total += self.count_piece(&text[pos..m.start()]);
            }
            total += self.count_piece(m.as_str());
            pos = m.end();
        }
        if pos < text.len() {
            total += self.count_piece(&text[pos..]);
        }
        total
    }

    fn count_piece(&self, piece: &str) -> usize {
        if piece.is_empty() {
            return 0;
        }
        let mut chars = piece.chars();
        let mut total = 0usize;
        loop {
            let chunk: String = chars.by_ref().take(MAX_PIECE_CHARS).collect();
            if chunk.is_empty() {
                break;
            }
            total += self.bpe_len(&chunk);
        }
        total
    }

    fn bpe_len(&self, piece: &str) -> usize {
        let unicode: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.bytes[b as usize])
            .collect();
        let mut word: Vec<String> = unicode.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word.len();
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..word.len() - 1 {
                let rank = self
                    .ranks
                    .get(word[i].as_str())
                    .and_then(|next| next.get(word[i + 1].as_str()))
                    .copied();
                if let Some(rank) = rank {
                    if best.map(|(r, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else {
                break;
            };
            let merged = format!("{}{}", word[i], word[i + 1]);
            word[i] = merged;
            word.remove(i + 1);
            if word.len() == 1 {
                break;
            }
        }
        word.len()
    }
}

pub fn install(dir: &Path) -> Result<(), String> {
    let tok = Tokenizer::load(dir)?;
    TOKENIZER
        .set(tok)
        .map_err(|_| "Qwen tokenizer already installed".to_string())
}

/// Token count when the Strata tokenizer is loaded. `None` before `install`.
pub fn count_tokens(text: &str) -> Option<usize> {
    TOKENIZER.get().map(|tok| tok.count(text))
}

/// GPT-2 byte-to-unicode map. Byte 32 becomes U+0120 (`Ġ`), which is how the
/// Strata vocab spells a leading space.
fn bytes_to_unicode() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!'..=b'~').map(|b| b as u32).collect();
    bs.extend(0xA1u32..=0xAC);
    bs.extend(0xAEu32..=0xFF);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec!['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).expect("byte-level unicode");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        Tokenizer::load(Path::new("tokenizers/coder-iq1_m")).expect("strata tokenizer")
    }

    #[test]
    fn space_byte_is_the_vocab_marker() {
        let bytes = bytes_to_unicode();
        assert_eq!(bytes[b' ' as usize], '\u{0120}');
    }

    #[test]
    fn counts_are_far_below_one_token_per_char() {
        let tok = tok();
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(100);
        let n = tok.count(&text);
        assert!(n > 0, "empty tokenization");
        assert!(
            n * 2 < text.chars().count(),
            "BPE should be well under one token per char, got {n} for {} chars",
            text.chars().count()
        );
    }

    #[test]
    fn matches_strata_prompt_delta() {
        let tok = tok();
        let short = "hello";
        let long = "The quick brown fox jumps over the lazy dog. ".repeat(50);
        let delta = tok.count(&long) - tok.count(short);
        // Strata usage.prompt_tokens for these two user messages, same template:
        // 552 - 53 = 499. Boundary merges can move that by a couple of tokens.
        assert!(
            (490..=510).contains(&delta),
            "content delta {delta} is not the 499 Strata reported"
        );
    }

    #[test]
    fn repeated_letters_are_not_one_token_each() {
        let tok = tok();
        let n = tok.count(&"x".repeat(8_000));
        assert!(
            n * 3 < 8_000,
            "repeated ASCII letters must collapse under BPE, got {n}"
        );
    }
}
