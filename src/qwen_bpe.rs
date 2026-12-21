//! Qwen2 byte-level BPE, the same tokenizer the Strata coder pack loads
//! (`vocab.json` + `merges.txt`, pre-tokenizer `qwen35` from llama.cpp).
//!
//! The context-overflow guard used to weigh characters. On the live English
//! and code transcript that counted a prompt the model reported as ~106k
//! tokens (41% of 262144) as 288653, and the proxy rejected it. This counts
//! the same way Strata does.

use fancy_regex::Regex;
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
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
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut pos = 0usize;
        for found in self.pre.find_iter(text) {
            let m = match found {
                Ok(m) => m,
                Err(_) => break,
            };
            if m.start() > pos {
                ranges.push((pos, m.start()));
            }
            ranges.push((m.start(), m.end()));
            pos = m.end();
        }
        if pos < text.len() {
            ranges.push((pos, text.len()));
        }
        self.count_ranges(text, &ranges)
    }

    fn count_ranges(&self, text: &str, ranges: &[(usize, usize)]) -> usize {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if ranges.len() < 4096 || threads == 1 {
            return ranges
                .iter()
                .map(|&(start, end)| self.count_piece(&text[start..end]))
                .sum();
        }
        let chunk = ranges.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for part in ranges.chunks(chunk) {
                workers.push(scope.spawn(move || {
                    part.iter()
                        .map(|&(start, end)| self.count_piece(&text[start..end]))
                        .sum::<usize>()
                }));
            }
            workers
                .into_iter()
                .map(|worker| worker.join().expect("tokenizer worker panicked"))
                .sum()
        })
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

    fn pair_rank(&self, left: &str, right: &str) -> Option<u32> {
        self.ranks
            .get(left)
            .and_then(|next| next.get(right))
            .copied()
    }

    fn bpe_len(&self, piece: &str) -> usize {
        let unicode: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.bytes[b as usize])
            .collect();
        let mut sym: Vec<String> = unicode.chars().map(|c| c.to_string()).collect();
        let n = sym.len();
        if n <= 1 {
            return n;
        }
        // Short pre-token pieces are the common case. Building a heap for each
        // one costs more than scanning a handful of pairs.
        if n <= 32 {
            return self.bpe_len_scan(sym);
        }
        // Same merge order as a left-to-right scan: lowest rank, then leftmost
        // pair. A heap avoids rescanning every pair after each merge, which is
        // what made a 180k-token prompt take hundreds of milliseconds.
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut generation = vec![0u32; n];
        let mut alive = n;
        let mut heap = BinaryHeap::new();
        let push_pair = |heap: &mut BinaryHeap<MergeCand>,
                         sym: &[String],
                         next: &[isize],
                         generation: &[u32],
                         i: usize| {
            let j = next[i];
            if j < 0 {
                return;
            }
            let j = j as usize;
            if let Some(rank) = self.pair_rank(&sym[i], &sym[j]) {
                heap.push(MergeCand {
                    rank,
                    index: i,
                    left_gen: generation[i],
                    right_gen: generation[j],
                });
            }
        };
        for i in 0..n {
            push_pair(&mut heap, &sym, &next, &generation, i);
        }
        while let Some(cand) = heap.pop() {
            let i = cand.index;
            let j = next[i];
            if j < 0 {
                continue;
            }
            let j = j as usize;
            if generation[i] != cand.left_gen || generation[j] != cand.right_gen {
                continue;
            }
            sym[i] = format!("{}{}", sym[i], sym[j]);
            generation[i] = generation[i].wrapping_add(1);
            generation[j] = generation[j].wrapping_add(1);
            let after = next[j];
            next[i] = after;
            if after >= 0 {
                prev[after as usize] = i as isize;
            }
            alive -= 1;
            if prev[i] >= 0 {
                push_pair(&mut heap, &sym, &next, &generation, prev[i] as usize);
            }
            push_pair(&mut heap, &sym, &next, &generation, i);
        }
        alive
    }

    fn bpe_len_scan(&self, mut word: Vec<String>) -> usize {
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(rank) = self.pair_rank(&word[i], &word[i + 1]) {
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

/// Lowest merge rank wins; equal ranks keep the leftmost pair, matching the
/// previous full scan.
struct MergeCand {
    rank: u32,
    index: usize,
    left_gen: u32,
    right_gen: u32,
}

impl PartialEq for MergeCand {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.index == other.index
    }
}
impl Eq for MergeCand {}
impl PartialOrd for MergeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.index.cmp(&self.index))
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

/// Count the prompt a Chat Completions request will send upstream.
///
/// The served model's usage arrives only on the final stream chunk, while
/// Claude Code reads the prompt size from Anthropic `message_start`. This
/// counts the translated request with the installed Qwen tokenizer: message
/// roles and text, tool calls, and tool schemas. Image bytes are not text, so
/// they are left to the provider's final usage.
pub fn count_chat_prompt_tokens(payload: &Value) -> Result<usize, String> {
    let tok = TOKENIZER
        .get()
        .ok_or_else(|| "Qwen tokenizer is not installed".to_string())?;
    let mut total = 0usize;
    if let Some(messages) = payload.get("messages").and_then(|m| m.as_array()) {
        for msg in messages {
            if let Some(role) = msg.get("role").and_then(|r| r.as_str()) {
                total += tok.count(role);
            }
            count_content(tok, msg.get("content"), &mut total);
            if let Some(tool_calls) = msg.get("tool_calls").and_then(|tc| tc.as_array()) {
                for tc in tool_calls {
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                            total += tok.count(name);
                        }
                        match func.get("arguments") {
                            Some(Value::String(args)) => total += tok.count(args),
                            Some(args) => total += tok.count(&args.to_string()),
                            None => {}
                        }
                    }
                }
            }
        }
    }
    if let Some(tools) = payload.get("tools").and_then(|t| t.as_array()) {
        for tool in tools {
            total += tok.count(&tool.to_string());
        }
    }
    Ok(total)
}

fn count_content(tok: &Tokenizer, content: Option<&Value>, total: &mut usize) {
    let Some(content) = content else {
        return;
    };
    if let Some(text) = content.as_str() {
        *total += tok.count(text);
        return;
    }
    let Some(parts) = content.as_array() else {
        return;
    };
    for part in parts {
        if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
            *total += tok.count(text);
        }
        if let Some(text) = part.as_str() {
            *total += tok.count(text);
        }
    }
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

    fn naive_bpe_len(tok: &Tokenizer, piece: &str) -> usize {
        let unicode: String = piece
            .as_bytes()
            .iter()
            .map(|&b| tok.bytes[b as usize])
            .collect();
        let mut word: Vec<String> = unicode.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word.len();
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(rank) = tok.pair_rank(&word[i], &word[i + 1]) {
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

    #[test]
    fn heap_merge_matches_left_to_right_scan() {
        let tok = tok();
        let samples = [
            "hello",
            "The quick brown fox jumps over the lazy dog.",
            "fn count_chat_prompt_tokens(payload: &Value) -> Result<usize, String>",
            "重复的中文提示词，加上 English identifiers_and_123",
        ];
        for sample in samples {
            assert_eq!(
                tok.bpe_len(sample),
                naive_bpe_len(&tok, sample),
                "merge order changed for {sample}"
            );
        }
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
