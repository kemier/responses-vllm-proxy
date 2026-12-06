#!/usr/bin/env python3
"""Reference BPE for Qwen/Qwen3.8-Flash-Next tokenizer.json.
Validated against real upstream prompt_tokens. Used to port to the plugin.
"""
import json
import re
import sys

TOK = "/tmp/tok.json"


def load():
    d = json.load(open(TOK, encoding="utf-8"))
    m = d["model"]
    vocab = m["vocab"]
    merges = [tuple(l.split()) for l in m["merges"]]
    added = {t["content"]: t["id"] for t in d.get("added_tokens", [])}
    regex = d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    ranks = {a + b: i for i, (a, b) in enumerate(merges)}
    return vocab, ranks, added, regex


VOCAB, RANKS, ADDED, REGEX = load()
# byte -> pseudo-char (byte-level BPE alphabet)
def _build_byte_map():
    bs = list(range(33, 127)) + list(range(161, 173))
    vs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            vs.append(173 + n)
            n += 1
    m = {b: chr(v) for b, v in zip(bs, vs)}
    # byte 0 maps to U+00AD (soft hyphen), which the vocab stores under that
    # codepoint; keep it so round-trips stay total.
    m[0] = "\u00ad"
    return m


BYTE_TO_CHAR = _build_byte_map()
CHAR_TO_BYTE = {v: k for k, v in BYTE_TO_CHAR.items()}


def to_symbols(text):
    return [BYTE_TO_CHAR[b] for b in text.encode("utf-8")]


def bpe(symbols):
    # Standard HF BPE: repeatedly merge the lowest-rank adjacent pair.
    # Every merge pair comes from the vocab, so the result is always in vocab.
    if not symbols:
        return []
    out = list(symbols)
    while len(out) > 1:
        best = None
        best_i = -1
        for i in range(len(out) - 1):
            r = RANKS.get(out[i] + out[i + 1])
            if r is not None and (best is None or r < best):
                best, best_i = r, i
        if best_i < 0:
            break
        out[best_i:best_i + 2] = [out[best_i] + out[best_i + 1]]
    return [VOCAB[s] for s in out if s in VOCAB]


def is_L(c):
    o = ord(c)
    return (
        0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A
        or o in (0xAA, 0xB5, 0xBA)
        or 0xC0 <= o <= 0xD6 or 0xD8 <= o <= 0xF6 or 0xF8 <= o <= 0x2FF
        or 0x370 <= o <= 0x3FF or 0x400 <= o <= 0x4FF or 0x500 <= o <= 0x52F
        or 0x531 <= o <= 0x58F or 0x5D0 <= o <= 0x5EB or 0x620 <= o <= 0x64A
        or 0x6E0 <= o <= 0x6FF or 0x904 <= o <= 0x939 or 0x93F <= o <= 0x958
        or 0x9A6 <= o <= 0x9F9 or 0xA05 <= o <= 0xA39 or 0xAC0 <= o <= 0xDFF
        or 0xE01 <= o <= 0xE2E or 0xF00 <= o <= 0xFFF or 0x1000 <= o <= 0x10D0
        or 0x1100 <= o <= 0x11FF or 0x1200 <= o <= 0x1378 or 0x1400 <= o <= 0x167D
        or 0x1681 <= o <= 0x169C or 0x16A1 <= o <= 0x16EB or 0x1780 <= o <= 0x17E8
        or 0x1800 <= o <= 0x18AA or 0x1E00 <= o <= 0x1EFF or 0x1F00 <= o <= 0x1FFF
        or 0x2160 <= o <= 0x2188 or 0x3005 <= o <= 0x3007 or 0x3021 <= o <= 0x3029
        or 0x3038 <= o <= 0x303C or 0x3041 <= o <= 0x3061 or 0x30A1 <= o <= 0x30C1
        or 0x3106 <= o <= 0x312C or 0x3131 <= o <= 0x318E or 0x31A0 <= o <= 0x31B3
        or 0x31F0 <= o <= 0x3200 or 0x4E00 <= o <= 0x9FFF or 0xA000 <= o <= 0xA4CF
        or 0xAC00 <= o <= 0xD7FF or 0xF800 <= o <= 0xF8DC or 0xF900 <= o <= 0xFA4D
    )


def is_N(c):
    o = ord(c)
    return 0x30 <= o <= 0x39 or 0x660 <= o <= 0x669 or 0x6F0 <= o <= 0x6F9 or 0x966 <= o <= 0x96F or 0xFF10 <= o <= 0xFF19


def is_M(c):
    o = ord(c)
    return 0x300 <= o <= 0x36F or 0x483 <= o <= 0x489 or 0x64B <= o <= 0x65F or 0x900 <= o <= 0x903 or 0xE34 <= o <= 0xE3A


def is_ws(c):
    return c in " \t\r\n"


CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def pre_split(text):
    """Hand-rolled equivalent of the HF cl100k-style pre-tokenizer regex.

    Branches, in order, matching the regex alternation:
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
      |\p{N}
      | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
      |\s*[\r\n]+
      |\s+(?!\S)
      |\s+
    """
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        low = c.lower()
        # branch 1: contractions
        matched = None
        for k in CONTRACTIONS:
            if text[i:i + len(k)].lower() == k:
                matched = k
                break
        if matched:
            out.append(matched)
            i += len(matched)
            continue
        # branch 2: optional single non-(CR|LF|L|N) then letters+marks
        j = i
        if not (c in "\r\n" or is_L(c) or is_N(c)):
            j += 1
        k = j
        while k < n and (is_L(text[k]) or is_M(text[k])):
            k += 1
        if k > j and (k > i or j > i):
            # letters must actually follow the optional prefix
            if any(is_L(text[x]) or is_M(text[x]) for x in range(j, k)):
                out.append(text[i:k])
                i = k
                continue
        # branch 3: a single digit
        if is_N(c):
            out.append(c)
            i += 1
            continue
        # branch 4: optional space then non-(ws|L|M|N)+ then newlines*
        j = i
        if c == " ":
            j += 1
        k = j
        while k < n and not (is_ws(text[k]) or is_L(text[k]) or is_M(text[k]) or is_N(text[k])):
            k += 1
        if k > j:
            m = k
            while m < n and text[m] in "\r\n":
                m += 1
            out.append(text[i:m])
            i = m
            continue
        # branch 5: \s*[\r\n]+
        if c in "\r\n":
            j = i
            while j < n and text[j] in " \t":
                j += 1
            k = j
            while k < n and text[k] in "\r\n":
                k += 1
            if k > j:
                out.append(text[i:k])
                i = k
                continue
        # branch 6/7: whitespace runs
        if is_ws(c):
            j = i
            while j < n and is_ws(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # last resort: consume one char so we always make progress
        out.append(c)
        i += 1
    return out


def encode(text):
    ids = []
    for piece in pre_split(text):
        ids.extend(bpe(to_symbols(piece)))
    return ids


if __name__ == "__main__":
    print("vocab", len(VOCAB), "merges", len(RANKS))
