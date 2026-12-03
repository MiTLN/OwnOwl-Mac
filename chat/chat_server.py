"""Local browser chat on top of the LES engine (Lookahead Expert Streaming).

Runs a MoE model that does not fit in RAM: non-expert weights stay in memory, experts
stream from SSD into a fixed slot pool (native C++ scheduler). Listens on 127.0.0.1 only.

  cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
  LES_NATIVE_LIB=les_native3.dylib python3 chat/chat_server.py --model <dir> --budget-gb 17 --port 8765
  open http://127.0.0.1:8765
"""
import argparse, glob, json, os, queue, struct, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import mlx.core as mx
from les_engine import footprint_mb, rss_mb
import les_engine7 as E  # v7: aligned expert pack (LES_PACK), actual-read counter

STATE = {"busy": False, "stop": False, "last": {}}
LOCK = threading.Lock()
JOBS = queue.Queue()  # all MLX work runs on the main thread (MLX streams are per thread)


def plan_slots(model_dir, budget_gb, L, Ex):
    nonexp, expert_bytes = 0, 0
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        for name, v in hd.items():
            if name == "__metadata__" or "vision" in name or "visual" in name or "mtp." in name:
                continue
            if E.EMBED_SSD and "embed_tokens" in name:
                continue
            size = v["data_offsets"][1] - v["data_offsets"][0]
            if ".switch_mlp." in name:
                if ".layers.0." in name:
                    expert_bytes += size // v["shape"][0]
            else:
                nonexp += size
    slots = int((budget_gb * 1e9 - nonexp - E.OVERHEAD_GB * 1e9) // expert_bytes)
    return max(64, slots), nonexp, expert_bytes


class Engine:
    def __init__(self, model_dir, budget_gb, slots, prefetch, threads):
        from mlx_lm import load
        mx.set_cache_limit(64 * 2**20)
        self.model, self.tok = load(model_dir, lazy=True)
        layers = E.get_layers(self.model)
        L, Ex = len(layers), layers[0].mlp.num_experts
        if E.EMBED_SSD:
            print(f"[chat] token embedding on SSD: {E.offload_embedding(self.model, model_dir)}", flush=True)
        if budget_gb:
            slots, nonexp, eb = plan_slots(model_dir, budget_gb, L, Ex)
            print(f"[chat] budget {budget_gb} GB -> {slots} slots ({slots*eb/1e9:.2f} GB experts, "
                  f"{slots/(L*Ex)*100:.1f}% of all), non-expert {nonexp/1e9:.2f} GB", flush=True)
        self.nat = E.Native(model_dir, slots, L, Ex, prefetch, threads)
        E.install(self.model, self.nat)
        mx.eval(self.model.parameters())
        self.info = {"model": os.path.basename(model_dir.rstrip("/")), "slots": slots, "budget_gb": budget_gb,
                     "experts_total": L * Ex, "layers": L, "experts_per_layer": Ex,
                     "slot_pool_GB": round(slots * self.nat.slot_bytes / 1e9, 2)}
        self.cache, self.cached = None, []
        print(f"[chat] ready: {self.info}; MLX active {mx.get_active_memory()/2**30:.2f} GiB", flush=True)

    def prompt_ids(self, messages, thinking):
        kw = {}
        try:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                enable_thinking=bool(thinking))
        except TypeError:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)

    def generate(self, messages, max_tokens, temp, top_p, thinking, emit):
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler
        ids = self.prompt_ids(messages, thinking)
        # reuse the KV/state cache when the new prompt extends what is already cached
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache
        reuse = 0
        if self.cache is not None:
            lcp = 0
            for a, b in zip(self.cached, ids):
                if a != b:
                    break
                lcp += 1
            if lcp == len(self.cached):
                reuse = lcp
            elif lcp > 0 and can_trim_prompt_cache(self.cache):
                trim_prompt_cache(self.cache, len(self.cached) - lcp)  # drop the diverging tail
                self.cached, reuse = self.cached[:lcp], lcp
        if reuse == 0:
            self.cache, self.cached = make_prompt_cache(self.model), []
        new = ids[reuse:] or ids[-1:]
        if not ids[reuse:]:  # identical prompt: rebuild to keep things simple
            self.cache, self.cached, reuse, new = make_prompt_cache(self.model), [], 0, ids
        sampler = make_sampler(temp=temp, top_p=top_p)
        import ctypes
        E.lib.les_reset_stats(self.nat.h)
        t0 = time.perf_counter()
        logits = self.model(mx.array(new)[None], cache=self.cache)
        tok = int(sampler(logits[:, -1, :]).item())
        t1 = time.perf_counter()
        self.cached = list(ids)
        det = self.tok.detokenizer; det.reset()
        eos = set(self.tok.eos_token_ids)
        out, last_emit = [], time.perf_counter()
        emit({"type": "start", "prompt_tokens": len(ids), "reused_tokens": reuse, "prefill_s": round(t1 - t0, 2)})
        while True:
            if tok in eos:
                break
            out.append(tok); self.cached.append(tok)
            det.add_token(tok)
            seg = det.last_segment
            if seg:
                emit({"type": "token", "text": seg})
            if len(out) >= max_tokens or STATE["stop"]:
                break
            logits = self.model(mx.array([[tok]]), cache=self.cache)
            tok = int(sampler(logits[:, -1, :]).item())
            if time.perf_counter() - last_emit > 0.5:
                last_emit = time.perf_counter()
                dt = last_emit - t1
                emit({"type": "progress", "tokens": len(out), "tok_s": round(len(out) / dt, 2) if dt > 0 else 0})
        det.finalize()
        if det.last_segment:
            emit({"type": "token", "text": det.last_segment})
        t2 = time.perf_counter()
        st = self.nat.stats()
        req = st["hit"] + st["prefetch_hit"] + st["miss"]
        stats = {"type": "done", "tokens": len(out), "prefill_s": round(t1 - t0, 2),
                 "decode_tok_s": round(len(out) / (t2 - t1), 2) if t2 > t1 else 0,
                 "total_s": round(t2 - t0, 2), "GB_from_SSD": round(st["bytes"] / 1e9, 2),
                 "SSD_GBps": round(st["bytes"] / 1e9 / (t2 - t0), 2) if t2 > t0 else 0,
                 "cache_hit_pct": round(100 * st["hit"] / req, 1) if req else 0,
                 "prefetch_hit_pct": round(100 * st["prefetch_hit"] / req, 1) if req else 0,
                 "miss_pct": round(100 * st["miss"] / req, 1) if req else 0,
                 "io_wait_s": round(st["wait_us"] / 1e6, 2),
                 "mlx_active_GiB": round(mx.get_active_memory() / 2**30, 2),
                 "rss_GiB": round(rss_mb() / 1024, 2), "stopped": STATE["stop"]}
        STATE["last"] = stats
        emit(stats)


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = open(os.path.join(HERE, "index.html"), "rb").read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif self.path == "/api/info":
            self._json(200, {**ENGINE.info, "busy": STATE["busy"], "last": STATE["last"],
                             "mlx_active_GiB": round(mx.get_active_memory() / 2**30, 2),
                             "rss_GiB": round(rss_mb() / 1024, 2)})
        elif self.path == "/api/footprint":
            self._json(200, {"footprint": footprint_mb()})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/api/stop":
            STATE["stop"] = True
            return self._json(200, {"ok": True})
        if self.path != "/api/chat":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n) or b"{}")
        if not LOCK.acquire(blocking=False):
            return self._json(409, {"error": "model is busy with another request"})
        try:
            STATE["busy"], STATE["stop"] = True, False
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache"); self.end_headers()

            events = queue.Queue()
            JOBS.put((req, events))
            while True:
                ev = events.get()
                if ev is None:
                    break
                try:
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    STATE["stop"] = True  # keep draining until the worker finishes
        finally:
            STATE["busy"] = False
            LOCK.release()


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--budget-gb", type=float, default=0)
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    ENGINE = Engine(a.model, a.budget_gb, a.slots, a.prefetch, a.threads)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[chat] open http://127.0.0.1:{a.port}", flush=True)
    while True:  # model worker on the main thread
        req, events = JOBS.get()
        try:
            ENGINE.generate(req.get("messages", []), int(req.get("max_tokens", 1024)),
                            float(req.get("temperature", 0.0)), float(req.get("top_p", 0.0)),
                            bool(req.get("thinking", False)), events.put)
        except Exception as e:  # report to the page instead of dying
            events.put({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            events.put(None)


if __name__ == "__main__":
    main()
