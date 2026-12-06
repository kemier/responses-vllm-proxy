#!/usr/bin/env python3
"""Validate the exact BPE against upstream, and pin the chat-template overhead."""
import json
import urllib.request

import bpe_ref as B  # noqa: provides pre_split, bpe, VOCAB, RANKS

BM = {int(k): v for k, v in json.load(open("/tmp/byte_map.json")).items()}


def enc(text):
    ids = []
    for piece in B.pre_split(text):
        ids.extend(B.bpe([BM[b] for b in piece.encode("utf-8")]))
    return ids


def real(text):
    req = json.dumps(
        {
            "model": "qwen3.8-flash-next-coder-iq1_m",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 1,
            "stream": False,
        }
    ).encode()
    r = urllib.request.urlopen(
        "http://127.0.0.1:8317/v1/chat/completions", data=req, timeout=120
    )
    return json.load(r)["usage"]["prompt_tokens"]


IM_START = chr(0x3c) + "|im_start|" + chr(0x3e)

if __name__ == "__main__":
    print("empty content: upstream=%d mine=%d" % (real(""), len(enc(""))))
    for label, piece in [
        ("user_nl", "user\n"),
        ("im_start_user", IM_START + "user\n"),
        ("im_end_nl", IM_START + "assistant\n" + chr(0x3c) + "|im_end|" + chr(0x3e) + "\n"),
    ]:
        print("%-14s mine=%d" % (label, len(enc(piece))))
