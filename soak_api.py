"""Long-run stability test against a running les_server: N sequential requests of mixed size.
Checks: every request finishes (timeout), memory does not creep from request to request, the kernel
peak footprint stays under the budget, greedy repeats of fixed prompts give identical text, and
cancelled requests free the engine.
Usage: python3 soak_api.py [--n 150] [--budget-gib 16] [--url http://127.0.0.1:8765] [--out review/soak.json]"""
import argparse, json, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--budget-gib", type=float, default=16)
ap.add_argument("--url", default="http://127.0.0.1:8765")
ap.add_argument("--out", default="review/soak.json")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--fixed-cache", action="store_true", help="let fixed prompts reuse the server's prefix KV cache")
a = ap.parse_args()
rnd = random.Random(a.seed)
CACHE_FIXED = bool(a.fixed_cache)  # default: fixed prompts are computed from scratch, so repeats must be identical


def req(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(a.url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read())


model = req("/v1/models")["data"][0]["id"]
max_ctx = req("/v1/models")["data"][0].get("max_context", 16384)
FIXED = {  # deterministic greedy prompts, repeated during the run: outputs must be identical
    "fx_colors": "Question: Name the three primary colors, comma separated.\nAnswer:",
    "fx_math": "Question: What is 17*23? Answer with the number and one short sentence.\nAnswer:",
    "fx_ru": "Вопрос: почему небо голубое? Ответь двумя предложениями.\nОтвет:",
}
WORDS = ("memory expert model token cache layer stream disk read write fast slow small large "
         "river mountain city garden window light sound paper stone glass").split()


def filler(n_words):
    return " ".join(rnd.choice(WORDS) for _ in range(n_words))


def make(i):
    k = rnd.random()
    if i % 10 == 0:
        name = rnd.choice(list(FIXED))  # plain-text completion: chat templates may insert the current date
        return name, {"prompt": FIXED[name], "max_tokens": 48, "temperature": 0, "cache_prompt": CACHE_FIXED, "_fixed": True}
    if k < 0.45:   # short chat
        return "short", {"messages": [{"role": "user", "content": "Write two sentences about " + filler(3)}],
                         "max_tokens": rnd.choice([16, 64, 128]), "temperature": rnd.choice([0, 0.7])}
    if k < 0.70:   # medium context ~1-3k tokens
        return "medium", {"messages": [{"role": "user", "content": "Summarize in one line: " + filler(rnd.randint(800, 2500))}],
                          "max_tokens": 32, "temperature": 0}
    if k < 0.80:   # long context ~6-12k tokens
        return "long", {"messages": [{"role": "user", "content": "One word answer, what is this text about? " + filler(rnd.randint(5000, min(11000, max_ctx - 3000)))}],
                        "max_tokens": 8, "temperature": 0}
    if k < 0.88:   # large max_tokens (elastic pool must shrink) but stopped early by a stop string
        return "big_max", {"messages": [{"role": "user", "content": "Count from 1 to 30 separated by spaces."}],
                           "max_tokens": 3000, "temperature": 0, "stop": [" 12"]}
    if k < 0.94:   # cancelled stream
        return "cancel", None
    return "completion", {"prompt": "The capital of Italy is", "max_tokens": 8, "temperature": 0}


def cancel_stream():
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Write a long story about the sea."}],
                       "max_tokens": 2000, "stream": True}).encode()
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(r, timeout=300)
    got = 0
    for line in resp:
        if line.startswith(b"data:"):
            got += 1
            if got >= 6:
                break
    resp.close()
    t = time.time()
    while req("/health").get("busy") and time.time() - t < 60:
        time.sleep(0.2)
    return {"chunks": got, "freed_s": round(time.time() - t, 2), "busy_after": req("/health").get("busy")}


log, fixed_out, problems = [], {}, []
t_start = time.time()
for i in range(a.n):
    kind, body = make(i)
    t0 = time.time()
    try:
        if kind == "cancel":
            info = cancel_stream(); ok = not info["busy_after"]
        elif kind == "completion":
            r = req("/v1/completions", {"model": model, **body}); info = {"text": r["choices"][0]["text"]}; ok = True
        else:
            fixed = body.pop("_fixed", False)
            if fixed:
                r = req("/v1/completions", {"model": model, **body}); txt = r["choices"][0]["text"]
            else:
                r = req("/v1/chat/completions", {"model": model, **body}); txt = r["choices"][0]["message"]["content"]
            info = {"usage": r["usage"], "finish": r["choices"][0]["finish_reason"], "chars": len(txt)}
            ok = True
            if kind.startswith("fx_"):
                fixed_out.setdefault(kind, txt)
                info["identical"] = txt == fixed_out[kind]
                ok = info["identical"]
    except Exception as e:  # noqa: BLE001
        info, ok = {"error": repr(e)}, False
    m = req("/metrics")
    rec = {"i": i, "kind": kind, "ok": ok, "s": round(time.time() - t0, 1), **info,
           "fp_GiB": m.get("footprint_GiB"), "peak_GiB": m.get("footprint_peak_GiB"),
           "slots": (m.get("last") or {}).get("slots_active"), "tok_s": (m.get("last") or {}).get("decode_tok_s"),
           "verify": m.get("verify"), "resizes": m.get("pool_resizes"),
           "slot_check": [(m.get("last") or {}).get("slot_check_after_resize"), (m.get("last") or {}).get("slot_check_after_request")]}
    sc = rec["slot_check"]
    if any(c and c[0] for c in sc):
        ok = False; rec["ok"] = False
    v = rec["verify"]
    if v and (v.get("equal") != v.get("checked") or v.get("equal_prefill", 0) != v.get("checked_prefill", 0)):
        ok = False; rec["ok"] = False
    log.append(rec)
    if not ok:
        problems.append(rec)
    print(f"[soak] {i:3d} {kind:10s} ok={ok} {rec['s']:6.1f}s fp {rec['fp_GiB']} peak {rec['peak_GiB']} slots {rec['slots']} "
          f"{rec.get('usage', {}).get('prompt_tokens', '')}", flush=True)

fps_idle = [r["fp_GiB"] for r in log if r["kind"] in ("short", "completion") and r["fp_GiB"]]
q = max(1, len(fps_idle) // 4)
summary = {"n": a.n, "minutes": round((time.time() - t_start) / 60, 1),
           "failed": len(problems), "problems": problems[:10],
           "kinds": {k: sum(1 for r in log if r["kind"] == k) for k in sorted(set(r["kind"] for r in log))},
           "fixed_prompts_identical": {k: all(r.get("identical", True) for r in log if r["kind"] == k) for k in FIXED},
           "footprint_after_short_GiB": {"first_quarter_mean": round(sum(fps_idle[:q]) / q, 3),
                                         "last_quarter_mean": round(sum(fps_idle[-q:]) / q, 3)},
           "peak_GiB": max(r["peak_GiB"] or 0 for r in log), "budget_GiB": a.budget_gib,
           "under_budget": max(r["peak_GiB"] or 0 for r in log) <= a.budget_gib,
           "verify_final": log[-1].get("verify"), "pool_resizes": log[-1].get("resizes"),
           "slot_mismatches": sum((c[0] if c else 0) for r in log for c in (r.get("slot_check") or []) if c)}
print("[soak] SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
json.dump({"summary": summary, "log": log}, open(a.out, "w"), indent=1, ensure_ascii=False)
