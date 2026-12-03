"""LES core: load a MoE model with experts streamed from SSD inside a fixed RAM budget, and generate.

Shared by the OpenAI-compatible server (les_server.py), the browser chat and the benchmark (bench.py).
Lossless: expert weights are the checkpoint's own bytes; routing is always the model's real router
(prediction only drives prefetch). Bit-exactness is verified by bench.py / LES_VERIFY.

Memory budget = non-expert weights + expert slot pool + KV reserve for max_ctx + measured overhead.
"""
import ctypes, glob, json, os, struct, time

import mlx.core as mx

import importlib
E = importlib.import_module(os.environ.get("LES_ENGINE", "les_engine7"))
import les_metrics as M

PREFILL_STEP = int(os.environ.get("LES_PREFILL_STEP", "512"))
ELASTIC = os.environ.get("LES_ELASTIC", "1") == "1"
EXT_SEQ = [int(v) for v in os.environ.get("LES_EXT_SEQ", "").split(",") if v]
CHECK = os.environ.get("LES_CHECK") == "1"
EXT_RAND = os.environ.get("LES_EXT_RAND") == "1"
ELASTIC_STEP = int(os.environ.get("LES_ELASTIC_STEP", "32"))  # extension size granularity, slots
# safety reserve kept free under the budget (both for the worst-case plan and for the elastic pool)
RESERVE_B = float(os.environ.get("LES_RESERVE_MIB", "256")) * 2**20
ELASTIC_MARGIN = max(RESERVE_B, float(os.environ.get("LES_ELASTIC_MARGIN_GB", "0")) * 1e9)  # vs the measured footprint


def model_sizes(model_dir, embed_ssd=None):
    """(non-expert bytes kept in RAM, bytes per expert, kv bytes per token, config)
    embed_ssd: whether the embedding table was really moved to SSD (only quantized tables can be)"""
    if embed_ssd is None:
        embed_ssd = E.EMBED_SSD
    nonexp, expert_bytes = 0, 0
    l0 = E.moe_layer_offset(model_dir) if hasattr(E, "moe_layer_offset") else 0
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        for name, v in hd.items():
            if name == "__metadata__" or "vision" in name or "visual" in name or "mtp." in name:
                continue
            if embed_ssd and ("embed_tokens" in name or "word_embeddings" in name):
                continue
            size = v["data_offsets"][1] - v["data_offsets"][0]
            if E.is_expert_tensor(name):
                if f".layers.{l0}." in name:
                    expert_bytes += size // v["shape"][0]
            else:
                nonexp += size
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    t = cfg.get("text_config", cfg)
    L = t["num_hidden_layers"]
    lt = t.get("layer_types")
    n_full = lt.count("full_attention") if lt else (L // t.get("full_attention_interval", 1))
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    kv_tok = n_full * 2 * t["num_key_value_heads"] * hd * 2  # K and V, bf16
    return nonexp, expert_bytes, kv_tok, t


class Engine:
    def __init__(self, model_dir, budget_bytes=0, slots=0, max_ctx=32768, prefetch=0, threads=32,
                 overhead_bytes=None, pack=None):
        from mlx_lm import load
        t0 = time.perf_counter()
        if pack:
            os.environ["LES_PACK"] = pack
        mx.set_cache_limit(64 * 2**20)
        self.model_dir, self.max_ctx = model_dir, max_ctx
        self.model, self.tok = load(model_dir, lazy=True)
        layers = E.get_layers(self.model)
        L = len(layers)
        Ex = E.n_experts(layers[0].mlp) if hasattr(E, "n_experts") else (getattr(layers[0].mlp, "num_experts", None) or layers[0].mlp.num_local_experts)
        self.embed_ssd = E.offload_embedding(self.model, model_dir) if E.EMBED_SSD else False
        nonexp, eb, kv_tok, tcfg = model_sizes(model_dir, self.embed_ssd)
        if not prefetch:  # measured: best lookahead width = experts the model routes per token (Qwen3.5 8, gpt-oss 4)
            prefetch = int(tcfg.get("num_experts_per_tok") or 8)
        # measured memory model (Qwen3.5-122B, M1 Max): base process/MLX overhead + prefill transient
        # (proportional to the prefill chunk) + per-context-token growth (KV + attention/state buffers)
        base_b = float(os.environ.get("LES_BASE_GB", "0.83")) * 1e9
        transient_b = float(os.environ.get("LES_PREFILL_GB_PER_512", "0.80")) * 1e9 * PREFILL_STEP / 512
        ctx_tok = max(kv_tok, int(float(os.environ.get("LES_CTX_KB_PER_TOKEN", "44")) * 1024 * kv_tok / 24576))
        margin_b = max(RESERVE_B, float(os.environ.get("LES_MARGIN_GB", "0.10")) * 1e9)
        if overhead_bytes is None:
            overhead_bytes = base_b + transient_b + margin_b
        kv_reserve = ctx_tok * max_ctx
        if budget_bytes:
            slots = int((budget_bytes - nonexp - kv_reserve - overhead_bytes) // eb)
        if slots < 16 + prefetch + 8:
            raise ValueError(f"budget too small: {slots} expert slots")
        # elastic pool: the base pool fits the worst case (max_ctx, full prefill chunk); while a request
        # needs less context, the unused reserve holds extra expert slots in a separate extension pool
        self._mem = dict(budget=budget_bytes, nonexp=nonexp, eb=eb, ctx_tok=ctx_tok, base=base_b,
                         transient=transient_b, margin=margin_b)
        ext_max = 0
        if budget_bytes and ELASTIC and E.ELASTIC:
            ext_max = max(0, self._slots_for(0, 64) - slots)
        self.nat = E.Native(model_dir, slots, L, Ex, prefetch, threads, ext_max=ext_max)
        E.install(self.model, self.nat)
        mx.eval(self.model.parameters())
        self.files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        M.evict_page_cache(self.files)  # mlx read the non-expert weights through the page cache
        self.cache, self.cached = None, []
        self.plan = {"budget_GB": round(budget_bytes / 1e9, 2) if budget_bytes else None,
                     "non_expert_GB": round(nonexp / 1e9, 2), "expert_MiB": round(eb / 2**20, 2),
                     "slots": slots, "slot_pool_GB": round(slots * self.nat.slot_bytes / 1e9, 2),
                     "experts_total": L * Ex, "slots_pct": round(100 * slots / (L * Ex), 1),
                     "kv_reserve_GB": round(kv_reserve / 1e9, 2), "kv_bytes_per_token": kv_tok,
                     "max_ctx": max_ctx, "overhead_GB": round(overhead_bytes / 1e9, 2),
                     "reserve_MiB": round(RESERVE_B / 2**20), "elastic_ext_max_slots": ext_max,
                     "elastic_ext_max_GB": round(ext_max * self.nat.slot_bytes / 1e9, 2),
                     "prefetch": prefetch, "threads": threads, "embed_on_ssd": self.embed_ssd,
                     "aligned_pack": os.environ.get("LES_PACK") or None,
                     "load_s": round(time.perf_counter() - t0, 1)}
        self.last = {}
        if os.environ.get("LES_WARMUP", "1") == "1":
            self.warmup()

    def warmup(self):
        """Tiny generation at load: MLX/Metal make one-time allocations (kernels, buffers, ~0.2 GiB) on the
        first request; doing it here lets the elastic pool see the real footprint before any user request."""
        t0 = time.perf_counter()
        for _ in self.generate(self.text_ids("Hello"), max_tokens=2):
            pass
        self.reset(); self.last = {}
        self.plan["warmup_s"] = round(time.perf_counter() - t0, 1)

    # ---------------------------------------------------------------- elastic pool
    def _slots_for(self, ctx_need, n_new):
        """expert slots that fit the budget for a request holding ctx_need tokens of context and
        prefilling n_new new tokens (same measured memory model as the base pool)"""
        m = self._mem
        tr = m["transient"] * min(PREFILL_STEP, max(64, n_new)) / PREFILL_STEP
        return int((m["budget"] - m["nonexp"] - m["ctx_tok"] * ctx_need - m["base"] - tr - m["margin"]) // m["eb"])

    def check_slots(self):
        """debug: number of resident expert components whose bytes differ from the file"""
        import numpy as np
        out = np.zeros(64, dtype=np.int32)
        E.lib.les_check.restype = ctypes.c_int; E.lib.les_check.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        n = E.lib.les_check(self.nat.h, out.ctypes.data_as(ctypes.c_void_p), 16)
        return n, out[:4 * min(n, 16)].reshape(-1, 4).tolist()

    def _fit_pool(self, ctx_need, n_new, grow_tokens):
        nat = self.nat
        if not nat.ext_max:
            return
        if EXT_SEQ:  # test hook: force a sequence of extension sizes, one per request
            self._seq_i = getattr(self, "_seq_i", -1) + 1
            nat.set_ext(EXT_SEQ[self._seq_i % len(EXT_SEQ)])
            return
        if EXT_RAND:  # test hook: random extension size before every request (many resizes)
            import random
            self._rng = getattr(self, "_rng", random.Random(7))
            nat.set_ext(self._rng.choice([0, 8, 16, 32, 48, 64, 96, 112, 128, nat.ext_max]))
            return
        want = self._slots_for(ctx_need, n_new) - nat.Pb
        # second bound from the measured footprint: everything not modelled (Python heap, Metal
        # overhead, allocator rounding) is in it; the request then adds KV/buffers for grow_tokens
        m = self._mem
        fp_base = M.rusage().get("phys_footprint", 0) - nat.ext_n * nat.slot_bytes
        tr = m["transient"] * min(PREFILL_STEP, max(64, n_new)) / PREFILL_STEP
        free = m["budget"] - fp_base - m["ctx_tok"] * grow_tokens - tr - ELASTIC_MARGIN
        want = min(want, int(free // nat.slot_bytes))
        want = max(0, min(nat.ext_max, (want // ELASTIC_STEP) * ELASTIC_STEP))
        # shrink at once (memory must be free before the KV grows); grow only by a real step
        if want < nat.ext_n or want >= nat.ext_n + 2 * ELASTIC_STEP or (want == nat.ext_max and want > nat.ext_n):
            nat.set_ext(want)

    # ---------------------------------------------------------------- prompts
    def chat_ids(self, messages, thinking=False):
        try:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                enable_thinking=bool(thinking))
        except TypeError:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)

    def text_ids(self, prompt):
        return self.tok.encode(prompt)

    # ---------------------------------------------------------------- cache reuse
    def _prepare_cache(self, ids):
        from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache
        reuse = 0
        if self.cache is not None:
            lcp = 0
            for a, b in zip(self.cached, ids):
                if a != b:
                    break
                lcp += 1
            if lcp == len(self.cached) and lcp < len(ids):
                reuse = lcp
            elif 0 < lcp < len(ids) and can_trim_prompt_cache(self.cache):
                trim_prompt_cache(self.cache, len(self.cached) - lcp)
                self.cached, reuse = self.cached[:lcp], lcp
        if reuse == 0:
            self.cache, self.cached = make_prompt_cache(self.model), []
        return reuse

    def reset(self):
        self.cache, self.cached = None, []

    # ---------------------------------------------------------------- generation
    def generate(self, ids, max_tokens=512, temperature=0.0, top_p=1.0, seed=None, stop_ids=None,
                 should_stop=None, logits_hook=None):
        """Yields ("token", id) for each generated token, then ("done", stats)."""
        from mlx_lm.sample_utils import make_sampler
        if len(ids) + max_tokens > self.max_ctx:
            raise ValueError(f"prompt {len(ids)} + max_tokens {max_tokens} exceeds max_ctx {self.max_ctx}")
        if seed is not None:
            mx.random.seed(int(seed))
        sampler = make_sampler(temp=temperature, top_p=top_p if top_p and top_p < 1.0 else 0.0)
        eos = set(self.tok.eos_token_ids) | set(stop_ids or [])
        E.lib.les_reset_stats(self.nat.h)
        io0 = M.rusage().get("diskio_bytesread", 0)
        t0, w0 = time.perf_counter(), time.time()
        reuse = self._prepare_cache(ids)  # drops an old KV cache first, so its memory is free
        if reuse:  # invariant: the KV cache holds exactly the reused prefix
            offs = {c.offset for c in self.cache if hasattr(c, "offset")}
            assert offs == {reuse}, f"KV cache offset {offs} != reused prefix {reuse}"
        new = ids[reuse:]
        t_fit = time.perf_counter()
        self._fit_pool(len(ids) + max_tokens, len(new), len(new) + max_tokens)
        t_fit = time.perf_counter() - t_fit
        chk_pre = self.check_slots() if CHECK else None
        mx.reset_peak_memory()
        for i in range(0, len(new) - 1, PREFILL_STEP):  # chunked prefill bounds activation memory
            chunk = new[i:min(i + PREFILL_STEP, len(new) - 1)]
            self.model(mx.array(chunk)[None], cache=self.cache)
            mx.eval([c.state for c in self.cache])
        logits = self.model(mx.array(new[-1:])[None], cache=self.cache)[:, -1, :]
        if logits_hook:
            logits_hook(logits)
        tok = int(sampler(logits).item())
        t1 = time.perf_counter()
        st_pre = self.nat.stats()  # split prefill / decode in the I/O counters
        wl_pre = getattr(self.nat, "wait_layer", None)
        wl_pre = None if wl_pre is None else wl_pre.copy()
        self.cached = list(ids)
        n = 0
        stop_reason = "length"
        while True:
            if tok in eos:
                stop_reason = "stop"
                break
            n += 1
            yield ("token", tok)
            if n >= max_tokens:
                break
            if should_stop and should_stop():
                stop_reason = "cancelled"
                break
            self.cached.append(tok)  # only tokens that are really in the KV cache (the last sampled one is not)
            logits = self.model(mx.array([[tok]]), cache=self.cache)[:, -1, :]
            if logits_hook:
                logits_hook(logits)
            tok = int(sampler(logits).item())
        t2 = time.perf_counter()
        M.evict_page_cache(self.files)  # embedding rows are small unaligned reads -> keep the cache empty
        st = self.nat.stats()
        req = st["hit"] + st["prefetch_hit"] + st["miss"]
        sd = {k: st[k] - st_pre.get(k, 0) for k in st}
        dreq = sd["hit"] + sd["prefetch_hit"] + sd["miss"]
        eb = self.nat.slot_bytes
        dec = {"decode_GB_per_token": round(sd.get("read_bytes", 0) / 1e9 / max(1, n - 1), 3),
               "decode_hit_pct": round(100 * sd["hit"] / dreq, 1) if dreq else 0,
               "decode_prefetch_hit_pct": round(100 * sd["prefetch_hit"] / dreq, 1) if dreq else 0,
               "decode_miss_pct": round(100 * sd["miss"] / dreq, 1) if dreq else 0,
               "decode_wasted_per_token": round(sd["prefetch_wasted"] / max(1, n - 1), 1),
               "decode_useful_GB_per_token": round((sd["prefetch_hit"] + sd["miss"]) * eb / 1e9 / max(1, n - 1), 3),
               "decode_cancelled_jobs": sd.get("cancelled_jobs", 0),
               "decode_wait_ms_per_token": round(sd["wait_us"] / 1e3 / max(1, n - 1), 1),
               "decode_ms_per_token": round((t2 - t1) * 1e3 / max(1, n - 1), 1),
               "mlx_active_GiB": round(mx.get_active_memory() / 2**30, 3),
               "mlx_peak_GiB": round(mx.get_peak_memory() / 2**30, 3),
               "mlx_cache_GiB": round(mx.get_cache_memory() / 2**30, 3)}
        if "ssd_busy_us" in sd and t2 > t1:
            dt_us = (t2 - t1) * 1e6
            dec["decode_ssd_busy_pct"] = round(100 * sd["ssd_busy_us"] / dt_us, 1)       # >=1 read in flight
            dec["decode_ssd_all_threads_pct"] = round(100 * sd["ssd_full_us"] / dt_us, 1)  # every worker reading
            dec["decode_GB_per_s"] = round(sd.get("read_bytes", 0) / 1e9 / (t2 - t1), 2)
            if wl_pre is not None:
                wl = (self.nat.wait_layer - wl_pre) / 1e3 / max(1, n - 1)
                dec["decode_wait_ms_by_layer"] = [round(float(v), 2) for v in wl]
        ru = M.rusage()
        self.last = {"prompt_tokens": len(ids), "reused_tokens": reuse, "completion_tokens": n,
                     "finish_reason": stop_reason,
                     "prefill_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3),
                     "prefill_tok_s": round((len(ids) - reuse) / (t1 - t0), 1) if t1 > t0 else 0,
                     "decode_tok_s": round((n - 1) / (t2 - t1), 3) if n > 1 and t2 > t1 else 0,
                     "engine_GB_read": round(st.get("read_bytes", st["bytes"]) / 1e9, 2),
                     "process_GB_read": round((ru.get("diskio_bytesread", 0) - io0) / 1e9, 2),
                     "GB_per_token": round(st.get("read_bytes", st["bytes"]) / 1e9 / max(1, n), 3),
                     "cache_hit_pct": round(100 * st["hit"] / req, 1) if req else 0,
                     "prefetch_hit_pct": round(100 * st["prefetch_hit"] / req, 1) if req else 0,
                     "miss_pct": round(100 * st["miss"] / req, 1) if req else 0,
                     "GB_wasted_prefetch": round(st["prefetch_wasted"] * self.nat.slot_bytes / 1e9, 2),
                     "io_wait_s": round(st["wait_us"] / 1e6, 3),
                     "io_wait_pct": round(100 * st["wait_us"] / 1e6 / (t2 - t0), 1) if t2 > t0 else 0,
                     "slots_active": self.nat.P, "ext_slots": self.nat.ext_n,
                     "pool_resize_s": round(t_fit, 3), "pool_resizes_total": self.nat.resizes,
                     "footprint_GiB": round(ru.get("phys_footprint", 0) / 2**30, 3),
                     "footprint_peak_GiB": round(ru.get("lifetime_max_phys_footprint", 0) / 2**30, 3),
                     **dec, "t_start": w0, "t_end": time.time()}
        if CHECK:
            self.last["slot_check_after_resize"] = chk_pre
            self.last["slot_check_after_request"] = self.check_slots()
        if os.environ.get("LES_REQ_LOG") == "1":
            print(f"[req] prompt {len(ids)} (+{len(new)} new) max_tokens {max_tokens} gen {n} slots {self.nat.P} "
                  f"fp {self.last['footprint_GiB']} peak {self.last['footprint_peak_GiB']} mlx_peak {dec['mlx_peak_GiB']}", flush=True)
        yield ("done", self.last)
