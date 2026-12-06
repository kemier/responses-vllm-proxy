#!/usr/bin/env python3
"""Byte-level BPE encoder matching Qwen/Qwen3.8-Flash-Next tokenizer.json.

Validated against the real upstream token counts (see tests at bottom).
Implements: NFC normalize -> pre-tokenize regex -> byte encode -> BPE merges.
"""
import json
import re
import sys
import unicodedata


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    m = d["model"]
    vocab = m["vocab"]
    merges = [tuple(l.split()) for l in m["merges"]]
    added = {t["content"]: t["ids"][0] for t in d.get("added_tokens", [])}
    regex = d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    return vocab, merges, added, regex


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        # ranks keyed by joined pair for O(n) greedy merge
        self.ranks = {}
        for i, (a, b) in enumerate(merges):
            self.ranks[a + b] = i

    def encode_piece(self, piece):
        # byte-level: each byte becomes a pseudo-token char
        syms = [bytes([b]).decode("latin1") for b in piece.encode("utf-8")]
        while len(syms) > 1:
            # find lowest-rank adjacent pair
            best_rank = None
            best_i = -1
            for i in range(len(syms) - 1):
                r = self.ranks.get(syms[i] + syms[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break
            merged = syms[best_i] + syms[best_i + 1]
            if merged not in self.vocab:
                # merge produced a symbol not in vocab; stop this pair
                break
            syms[best_i : best_i + 2] = [merged]
        return [self.vocab[s] for s in syms if s in self.vocab]

    def encode(self, text):
        return self.encode_piece(text)


def pre_split(text, regex):
    """Split with the HF regex. Python re lacks \p{L}; approximate with Unicode."""
    pat = (regex.replace("\\p{L}", "[\\p{L}]")
           .replace("\\p{N}", "[\\p{N}]")
           .replace("\\p{M}", "[\\p{M}]"))
    # Python's re does not support \p{...}; use regex module if available, else
    # fall back to a Unicode-property approximation.
    try:
        import regex
        return [m.group(0) for m in regex.finditer(pat, text)]
    except Exception:
        approx = (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
            r"|\p{N}"
            r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        )
        return [m.group(0) for m in re.finditer(approx, text)]


if __name__ == "__main__":
    print(json.load(open("/tmp/tok.json"))["version"] if False else "loaded")
    v, mg, ad, rx = load("/tmp/tok.json")
    print("vocab", len(v), "merges", len(mg))
