"""OpenAI-compatible local server for MoE models streamed from SSD (LES core).

  LES_NATIVE_LIB=les_native5.dylib python3 les_server.py <model_dir> --pack <aligned_pack> \
      --budget-gib 16 --max-ctx 32768 [--port 8765] [--name qwen3.5-122b-a10b]

Endpoints (127.0.0.1 only):
  GET  /health                 liveness, busy flag, queue length
  GET  /v1/models              the loaded model
  POST /v1/chat/completions    OpenAI chat API (stream / non-stream, stop, seed, temperature, top_p,
                               max_tokens | max_completion_tokens, stream_options.include_usage,
                               chat_template_kwargs.enable_thinking)
  POST /v1/completions         plain text completion
  GET  /metrics                memory plan, live footprint + kernel peak, last request stats
  GET  /                       browser chat (chat/index.html; uses /api/chat, /api/info, /api/stop)
All model work runs on the main thread (MLX streams are per thread); HTTP handlers queue jobs.
"""
import argparse, json, os, queue, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

JOBS = queue.Queue()
STATE = {"busy": False, "queued": 0, "served": 0, "errors": 0}
ENGINE, MODEL_NAME, MAX_QUEUE = None, "les-model", 16
LOCK = threading.Lock()


class Job:
    def __init__(self, kind, body):
        self.kind, self.body = kind, body
        self.events = queue.Queue()
        self.cancel = False


class ApiError(Exception):
    def __init__(self, code, msg, typ="invalid_request_error"):
        super().__init__(msg); self.code, self.msg, self.typ = code, msg, typ


# ----------------------------------------------------------------------------- worker (main thread)
def _stops(body):
    s = body.get("stop")
    if s is None:
        return []
    return [s] if isinstance(s, str) else [x for x in s if x][:4]


def run_job(job):
    eng, b = ENGINE, job.body
    if job.kind == "chat":
        msgs = b.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ApiError(400, "'messages' must be a non-empty list")
        tk = b.get("chat_template_kwargs") or {}
        thinking = bool(tk.get("enable_thinking", b.get("thinking", False)))
        ids = eng.chat_ids([{"role": m.get("role", "user"), "content": _content(m.get("content"))} for m in msgs], thinking)
    else:
        p = b.get("prompt", "")
        if isinstance(p, list):
            p = p[0] if p else ""
        ids = eng.text_ids(p)
    max_tokens = int(b.get("max_completion_tokens") or b.get("max_tokens") or 1024)
    if max_tokens < 1:
        raise ApiError(400, "max_tokens must be >= 1")
    if len(ids) + max_tokens > eng.max_ctx:
        if len(ids) >= eng.max_ctx:
            raise ApiError(400, f"prompt is {len(ids)} tokens; this server's context limit is {eng.max_ctx}",
                           "context_length_exceeded")
        max_tokens = eng.max_ctx - len(ids)
    temp = float(b.get("temperature", 0.7 if job.kind == "chat" else 1.0) or 0.0)
    top_p = float(b.get("top_p", 1.0) or 1.0)
    stops = _stops(b)
    if b.get("cache_prompt", True) is False:  # like llama.cpp: recompute the whole prompt, no prefix KV reuse
        eng.reset()                            # (prefix reuse changes the arithmetic of the prefill, not the weights)
    det = eng.tok.detokenizer; det.reset()
    emitted, hold = "", max((len(s) for s in stops), default=0)
    job.events.put(("start", {"prompt_tokens": len(ids)}))
    finish, stats = "length", None
    full = ""
    for kind, v in eng.generate(ids, max_tokens=max_tokens, temperature=temp, top_p=top_p,
                                seed=b.get("seed"), should_stop=lambda: job.cancel):
        if kind == "token":
            det.add_token(v)
            full += det.last_segment
            cut = min((full.find(s) for s in stops if s in full), default=-1)
            if cut >= 0:
                if cut > len(emitted):
                    job.events.put(("text", full[len(emitted):cut]))
                emitted = full[:cut]; finish = "stop"; job.cancel = True
                continue
            safe = len(full) - hold if hold else len(full)
            if safe > len(emitted):
                job.events.put(("text", full[len(emitted):safe])); emitted = full[:safe]
        else:
            stats = v
    if finish != "stop":
        det.finalize(); full += det.last_segment
        if len(full) > len(emitted):
            job.events.put(("text", full[len(emitted):])); emitted = full
        finish = "stop" if stats["finish_reason"] == "stop" else ("length" if stats["finish_reason"] == "length" else "stop")
    stats["finish_reason"] = finish
    job.events.put(("done", stats))


def _content(c):
    if isinstance(c, list):  # OpenAI content parts
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return c or ""


def worker_loop():
    while True:
        job = JOBS.get()
        STATE["queued"] = JOBS.qsize(); STATE["busy"] = True
        try:
            run_job(job)
            STATE["served"] += 1
        except ApiError as e:
            job.events.put(("error", e))
        except Exception as e:  # never kill the server
            STATE["errors"] += 1
            job.events.put(("error", ApiError(500, f"{type(e).__name__}: {e}", "server_error")))
        finally:
            STATE["busy"] = False
            job.events.put(None)


# ----------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(b)

    def _err(self, e):
        self._send(e.code, {"error": {"message": e.msg, "type": e.typ, "code": e.typ}})

    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "*"),
                     ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"), ("Content-Length", "0")):
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        import les_metrics as M
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "chat", "index.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/health":
            return self._send(200, {"status": "ok", "busy": STATE["busy"], "queue": JOBS.qsize()})
        if p == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": int(START),
                                                                  "owned_by": "local", "max_context": ENGINE.max_ctx}]})
        if p in ("/metrics", "/api/info", "/api/footprint"):
            ru = M.rusage()
            return self._send(200, {"model": MODEL_NAME, "plan": ENGINE.plan, **STATE, "last": ENGINE.last,
                                    "footprint_GiB": round(ru["phys_footprint"] / 2**30, 3),
                                    "footprint_peak_GiB": round(ru["lifetime_max_phys_footprint"] / 2**30, 3),
                                    "slots": ENGINE.plan["slots"], "budget_gb": ENGINE.plan["budget_GB"],
                                    "slot_pool_GB": ENGINE.plan["slot_pool_GB"],
                                    "verify": dict(sys.modules["les_engine7"].VSTAT) if sys.modules["les_engine7"].VERIFY_ORIG else None,
                                    "pool_resizes": ENGINE.nat.resizes})
        self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def _body(self):
        n = int(self.headers.get("Content-Length", "0"))
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise ApiError(400, "invalid JSON body")

    def do_POST(self):
        p = self.path.split("?")[0]
        try:
            if p == "/api/stop":
                with LOCK:
                    for j in list(ACTIVE):
                        j.cancel = True
                return self._send(200, {"ok": True})
            body = self._body()
            if p == "/v1/chat/completions":
                return self._openai(Job("chat", body), chat=True)
            if p == "/v1/completions":
                return self._openai(Job("text", body), chat=False)
            if p == "/api/chat":  # legacy browser chat protocol
                body.setdefault("stream", True)
                body["temperature"] = body.get("temperature", 0.0)
                return self._legacy(Job("chat", body))
            raise ApiError(404, "not found")
        except ApiError as e:
            self._err(e)

    def _submit(self, job):
        if JOBS.qsize() >= MAX_QUEUE:
            raise ApiError(429, "server busy: too many queued requests", "rate_limit_exceeded")
        with LOCK:
            ACTIVE.add(job)
        JOBS.put(job)

    def _events(self, job):
        try:
            while True:
                ev = job.events.get()
                if ev is None:
                    return
                yield ev
        finally:
            with LOCK:
                ACTIVE.discard(job)

    def _openai(self, job, chat):
        self._submit(job)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created, stream = int(time.time()), bool(job.body.get("stream"))
        obj = "chat.completion" if chat else "text_completion"
        if not stream:
            text, stats = "", None
            for kind, v in self._events(job):
                if kind == "error":
                    return self._err(v)
                if kind == "text":
                    text += v
                elif kind == "done":
                    stats = v
            choice = ({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": stats["finish_reason"]}
                      if chat else {"index": 0, "text": text, "finish_reason": stats["finish_reason"]})
            return self._send(200, {"id": rid, "object": obj, "created": created, "model": MODEL_NAME,
                                    "choices": [choice], "usage": _usage(stats), "les_stats": stats})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Connection", "close"); self.end_headers()
        self.close_connection = True
        chunk_obj = "chat.completion.chunk" if chat else "text_completion"
        inc_usage = bool((job.body.get("stream_options") or {}).get("include_usage"))

        def send(payload):
            self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()

        try:
            first = True
            for kind, v in self._events(job):
                if kind == "error":
                    send({"error": {"message": v.msg, "type": v.typ}}); break
                if kind == "text":
                    delta = ({"role": "assistant", "content": v} if first else {"content": v}) if chat else None
                    send({"id": rid, "object": chunk_obj, "created": created, "model": MODEL_NAME,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": None} if chat
                                      else {"index": 0, "text": v, "finish_reason": None}]})
                    first = False
                elif kind == "done":
                    send({"id": rid, "object": chunk_obj, "created": created, "model": MODEL_NAME,
                          "choices": [{"index": 0, "delta": {}, "finish_reason": v["finish_reason"]} if chat
                                      else {"index": 0, "text": "", "finish_reason": v["finish_reason"]}]})
                    if inc_usage:
                        send({"id": rid, "object": chunk_obj, "created": created, "model": MODEL_NAME,
                              "choices": [], "usage": _usage(v)})
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            job.cancel = True
            for _ in self._events(job):  # drain until the worker finishes
                pass

    def _legacy(self, job):
        self._submit(job)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8"); self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close"); self.end_headers()
        self.close_connection = True
        t1, n, last = None, 0, time.perf_counter()
        try:
            for kind, v in self._events(job):
                if kind == "error":
                    ev = {"type": "error", "error": v.msg}
                elif kind == "start":
                    ev = {"type": "start", **v}
                elif kind == "text":
                    n += 1; t1 = t1 or time.perf_counter()
                    ev = {"type": "token", "text": v}
                elif kind == "done":
                    ev = {"type": "done", "tokens": v["completion_tokens"], "prefill_s": v["prefill_s"],
                          "decode_tok_s": v["decode_tok_s"], "total_s": round(v["prefill_s"] + v["decode_s"], 2),
                          "GB_from_SSD": v["engine_GB_read"],
                          "SSD_GBps": round(v["engine_GB_read"] / max(1e-9, v["prefill_s"] + v["decode_s"]), 2),
                          "cache_hit_pct": v["cache_hit_pct"], "prefetch_hit_pct": v["prefetch_hit_pct"],
                          "miss_pct": v["miss_pct"], "io_wait_s": v["io_wait_s"],
                          "mlx_active_GiB": v["footprint_GiB"], "rss_GiB": v["footprint_peak_GiB"],
                          "stopped": v["finish_reason"] == "cancelled"}
                else:
                    continue
                self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
                if kind == "text" and time.perf_counter() - last > 0.5 and t1:
                    last = time.perf_counter()
                    pr = {"type": "progress", "tokens": n, "tok_s": round(n / (last - t1), 2) if last > t1 else 0}
                    self.wfile.write(f"data: {json.dumps(pr)}\n\n".encode()); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            job.cancel = True
            for _ in self._events(job):
                pass


def _usage(st):
    return {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
            "total_tokens": st["prompt_tokens"] + st["completion_tokens"]}


ACTIVE = set()
START = time.time()


def main():
    global ENGINE, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--pack", default=None, help="page-aligned expert pack (make_aligned_pack.py)")
    ap.add_argument("--budget-gb", type=float, default=0)
    ap.add_argument("--budget-gib", type=float, default=0)
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--prefetch", type=int, default=0, help="lookahead experts per layer (0 = the model's experts per token)")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    import les_core as C
    budget = a.budget_gib * 2**30 if a.budget_gib else a.budget_gb * 1e9
    ENGINE = C.Engine(a.model_dir, budget_bytes=budget, slots=a.slots, max_ctx=a.max_ctx,
                      prefetch=a.prefetch, threads=a.threads, pack=a.pack)
    MODEL_NAME = a.name or os.path.basename(a.model_dir.rstrip("/"))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[les] {MODEL_NAME} ready: {json.dumps(ENGINE.plan)}", flush=True)
    print(f"[les] OpenAI API at http://127.0.0.1:{a.port}/v1  (chat UI: http://127.0.0.1:{a.port}/)", flush=True)
    worker_loop()


if __name__ == "__main__":
    main()
