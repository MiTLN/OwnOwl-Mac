"""Async safety: cancel a streaming generation and immediately send the next request, many times.
Run against a server started with LES_CHECK=1 (slot bytes vs disk after every request) and, to stress
the pool, LES_EXT_RAND=1 (random extension size before every request).
Checks per cycle: the follow-up fixed completion is identical to the first one (computed from scratch),
no expert slot differs from its bytes on disk, the engine is free afterwards.
Usage: python3 cancel_race.py [--n 100] [--url http://127.0.0.1:8765] [--out review/cancel_race.json]"""
import argparse, json, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--url", default="http://127.0.0.1:8765")
ap.add_argument("--out", default="review/cancel_race.json")
a = ap.parse_args()
rnd = random.Random(3)


def post(path, body, timeout=600):
    r = urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def get(path):
    return json.loads(urllib.request.urlopen(a.url + path, timeout=60).read())


model = get("/v1/models")["data"][0]["id"]
FIXED = {"model": model, "prompt": "Question: Name the three primary colors, comma separated.\nAnswer:",
         "max_tokens": 32, "temperature": 0, "cache_prompt": False}
STORIES = ["Write a long story about the sea.", "Explain in detail how SSDs work.", "List 200 animals, one per line."]
ref = post("/v1/completions", FIXED)["choices"][0]["text"]
log, bad = [], 0
for i in range(a.n):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": rnd.choice(STORIES)}],
                       "max_tokens": 2000, "stream": True}).encode()
    resp = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", body,
                                                         {"Content-Type": "application/json"}), timeout=600)
    want, got = rnd.randint(1, 12), 0
    for line in resp:
        if line.startswith(b"data:"):
            got += 1
            if got >= want:
                break
    resp.close()  # cancel mid-generation; the next request is sent at once (it queues behind the cancelled one)
    t0 = time.time()
    txt = post("/v1/completions", FIXED)["choices"][0]["text"]
    m = get("/metrics"); last = m.get("last") or {}
    chk = [last.get("slot_check_after_resize"), last.get("slot_check_after_request")]
    mism = sum(c[0] for c in chk if c)
    ok = txt == ref and mism == 0 and not get("/health").get("busy")
    bad += not ok
    rec = {"i": i, "chunks_before_cancel": got, "follow_s": round(time.time() - t0, 1), "identical": txt == ref,
           "slot_mismatches": mism, "slots": last.get("slots_active"), "resizes": m.get("pool_resizes"), "ok": ok}
    log.append(rec)
    print(f"[race] {i:3d} cancel after {got:2d} chunks, follow-up {rec['follow_s']:5.1f}s identical={rec['identical']} "
          f"slot_mismatch={mism} slots={rec['slots']} resizes={rec['resizes']} ok={ok}", flush=True)
summary = {"n": a.n, "failed": bad, "all_identical": all(r["identical"] for r in log),
           "slot_mismatches": sum(r["slot_mismatches"] for r in log), "pool_resizes": log[-1]["resizes"] if log else 0}
print("[race] SUMMARY " + json.dumps(summary), flush=True)
json.dump({"summary": summary, "log": log}, open(a.out, "w"), indent=1)
