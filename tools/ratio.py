import json, urllib.request, random

def real(t):
    req = json.dumps({
        "model": "qwen3.8-flash-next-coder-iq1_m",
        "messages": [{"role": "user", "content": t}],
        "max_tokens": 1,
        "stream": False,
    }).encode()
    return json.load(urllib.request.urlopen(
        "http://127.0.0.1:8317/v1/chat/completions", data=req, timeout=150
    ))["usage"]["prompt_tokens"]

random.seed(1)
code = "\n".join(
    "x{}=a*{}+b^c//{}".format(random.randint(0, 9999), i, i % 7, i % 5)
    for i in range(4000)
)
r = real(code)
print("CODE ascii: chars", len(code), "tokens", r, "chars/tok=%.2f" % (len(code) / r))

cjk = "".join(chr(0x4e00 + (i % 2000)) for i in range(8000))
rc = real(cjk)
print("CJK: chars", len(cjk), "tokens", rc, "tok/char=%.2f" % (rc / len(cjk)))
