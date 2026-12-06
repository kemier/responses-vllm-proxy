import json, urllib.request, random

def call(body):
    req = urllib.request.Request(
        "http://127.0.0.1:8317/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST")
    try:
        return json.load(urllib.request.urlopen(req, timeout=250)), "200"
    except urllib.error.HTTPError as e:
        txt = e.read().decode(errors="replace")
        return {"_raw": txt[:400]}, e.code

random.seed(1)
def code(n):
    return "\n".join(
        "x{}=a*{}+b^c//{}".format(random.randint(0, 9999), i, i % 7, i % 5)
        for i in range(n))

for n in (12000, 13500, 14000):
    body = {"model": "qwen3.8-flash-next-coder-iq1_m",
            "messages": [{"role": "user", "content": code(n)}],
            "max_tokens": 4, "stream": False}
    r, c = call(body)
    if c == "200":
        print("n", n, "-> 200, real prompt tokens:", r["usage"]["prompt_tokens"], flush=True)
    else:
        print("n", n, "-> HTTP", c, "guard est:", r.get("_raw", "")[:120], flush=True)
