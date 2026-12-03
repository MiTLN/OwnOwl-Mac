"""End-to-end test of les_server.py's OpenAI-compatible API (stdlib only; uses the `openai` SDK too if installed).
Usage: python3 test_api.py [base_url]   (default http://127.0.0.1:8765)"""
import json, socket, sys, threading, time, urllib.error, urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765").rstrip("/")
OK, FAIL = [], []


def req(path, body=None, stream=False, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(r, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    if stream:
        return resp.status, resp
    return resp.status, json.loads(resp.read())


def check(name, cond, info=""):
    (OK if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}", flush=True)


def sse(resp):
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: "):
            d = line[6:]
            if d == "[DONE]":
                return
            yield json.loads(d)


MSG = [{"role": "user", "content": "Name three primary colors, comma separated, nothing else."}]

st, h = req("/health"); check("health", st == 200 and h.get("status") == "ok", h)
st, m = req("/v1/models"); check("models", st == 200 and m["data"] and m["data"][0]["id"], m["data"][0]["id"] if st == 200 else m)
model = m["data"][0]["id"]

t = time.time()
st, r = req("/v1/chat/completions", {"model": model, "messages": MSG, "max_tokens": 24, "temperature": 0})
txt = r["choices"][0]["message"]["content"] if st == 200 else ""
check("chat non-stream", st == 200 and len(txt) > 0 and r["usage"]["completion_tokens"] > 0,
      f"{txt!r} usage={r.get('usage')} {r.get('les_stats', {}).get('decode_tok_s')} tok/s, {time.time()-t:.1f}s")

st, resp = req("/v1/chat/completions", {"model": model, "messages": MSG, "max_tokens": 24, "temperature": 0,
                                        "stream": True, "stream_options": {"include_usage": True}}, stream=True)
chunks = list(sse(resp)) if st == 200 else []
stxt = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
usage = [c["usage"] for c in chunks if c.get("usage")]
fin = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]
check("chat stream == non-stream (greedy)", stxt == txt, f"{stxt!r}")
check("stream finish_reason + usage chunk", bool(fin) and bool(usage), f"{fin} {usage}")

st, r = req("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Count from 1 to 20 separated by spaces."}],
                                     "max_tokens": 80, "temperature": 0, "stop": [" 7"]})
c = r["choices"][0] if st == 200 else {}
check("stop sequence", st == 200 and " 7" not in c["message"]["content"] and c["finish_reason"] == "stop", repr(c.get("message", {}).get("content")))

st, r = req("/v1/chat/completions", {"model": model, "messages": MSG, "max_tokens": 3, "temperature": 0})
check("max_tokens -> finish_reason length", st == 200 and r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3, r.get("usage"))

body = {"model": model, "messages": [{"role": "user", "content": "Write one sentence about the sea."}], "max_tokens": 20,
        "temperature": 0.9, "top_p": 0.95, "seed": 1234}
s1, r1 = req("/v1/chat/completions", body); s2, r2 = req("/v1/chat/completions", body)
check("seed reproducible (temperature 0.9)", s1 == s2 == 200 and r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"],
      repr(r1["choices"][0]["message"]["content"]) if s1 == 200 else r1)

st, r = req("/v1/completions", {"model": model, "prompt": "The capital of France is", "max_tokens": 5, "temperature": 0})
check("completions endpoint", st == 200 and r["choices"][0]["text"], repr(r["choices"][0]["text"]) if st == 200 else r)

mx_ctx = m["data"][0].get("max_context", 32768)
st, r = req("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "word " * (mx_ctx + 100)}], "max_tokens": 5})
check("context too long -> 400", st == 400 and "context" in json.dumps(r), r.get("error", {}).get("type"))

st, r = req("/v1/chat/completions", {"model": model, "messages": []})
check("bad request -> 400", st == 400, r.get("error", {}).get("message"))

# concurrency: two requests at once are queued and both succeed
res = [None, None]
def worker(i):
    res[i] = req("/v1/chat/completions", {"model": model, "messages": MSG, "max_tokens": 12, "temperature": 0})
ths = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
check("2 concurrent requests queued, both OK", all(x and x[0] == 200 for x in res))

# cancellation: open a long stream, read a few chunks, drop the connection; server must free up quickly
host, port = BASE.split("//")[1].split(":"); port = int(port)
s = socket.create_connection((host, port))
payload = json.dumps({"model": model, "messages": [{"role": "user", "content": "Write a very long essay about rivers."}],
                      "max_tokens": 2000, "stream": True}).encode()
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
          + str(len(payload)).encode() + b"\r\n\r\n" + payload)
got = b""
while got.count(b"data: ") < 5:
    got += s.recv(4096)
s.close()
t = time.time()
while True:
    _, h = req("/health")
    if not h["busy"] or time.time() - t > 30:
        break
    time.sleep(0.3)
check("client disconnect cancels generation", not h["busy"], f"freed after {time.time()-t:.1f}s")

st, mt = req("/metrics")
check("metrics", st == 200 and mt["footprint_peak_GiB"] > 0, f"footprint now {mt.get('footprint_GiB')} GiB, peak {mt.get('footprint_peak_GiB')} GiB")

try:
    from openai import OpenAI
    cl = OpenAI(base_url=BASE + "/v1", api_key="local")
    out = cl.chat.completions.create(model=model, messages=MSG, max_tokens=16, temperature=0)
    check("openai SDK chat", bool(out.choices[0].message.content), repr(out.choices[0].message.content))
    acc = "".join((ch.choices[0].delta.content or "") for ch in cl.chat.completions.create(
        model=model, messages=MSG, max_tokens=16, temperature=0, stream=True) if ch.choices)
    check("openai SDK stream", bool(acc), repr(acc))
except ImportError:
    print("SKIP  openai SDK not installed")

print(f"\n{len(OK)} passed, {len(FAIL)} failed: {FAIL}")
sys.exit(1 if FAIL else 0)
