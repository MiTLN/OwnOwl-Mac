"""LES engine — Lookahead Expert Streaming for MoE LLMs on Apple Silicon (MLX), lossless.

Ideas implemented:
  1. Slot pool: ONE preallocated MLX tensor per expert component with P slots. Experts are
     read from SSD with preadv() straight into slot memory (zero CPU copies), and the GPU
     computes with gather_qmm on slot ids (no per-layer stacking/copy). RAM is fixed by P.
  2. Per-layer temporal cache: each layer keeps up to q experts of the most recent token
     (ranked by router weight) instead of a global LRU, which thrashes on the 48-layer cycle.
  3. Exact lookahead router: next layer's router input = x_L * (w_{L+1}/w_L) (RMSNorm is
     scale invariant). Predicted experts of layer L+1 are read while layer L computes.
  4. F_NOCACHE: no hidden macOS file cache, so the RAM budget is honest.
Outputs must equal normal greedy decoding (checked against a resident reference).

Usage:
  python3 les_engine.py reference <model_dir> <out.json> [max_tokens]     # resident, normal mlx_lm
  python3 les_engine.py run <model_dir> <ref.json> --slots P [--prefetch N] [--threads T]
"""
import argparse, collections, concurrent.futures as cf, fcntl, glob, json, os, struct, subprocess, sys, time
import numpy as np
import mlx.core as mx

PROMPTS = {
    "explain_en": "Explain, in practical terms, how to design a memory hierarchy for serving Mixture-of-Experts language models, including DRAM, NAND SSD, prefetching and energy.",
    "code_py": "Write a Python function that parses a CSV file of transactions (date, amount, category), and returns monthly totals per category. Include type hints and a short docstring.",
    "chat_ru": "Расскажи простыми словами, почему небо голубое, и приведи пару интересных фактов о свете.",
}
PROJ = ("gate_proj", "up_proj", "down_proj")
COMP = ("weight", "scales", "biases")


def footprint_mb():
    try:
        out = subprocess.run(["footprint", str(os.getpid())], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if "Footprint:" in line or "phys_footprint:" in line:
                return line.strip()
    except Exception as e:
        return f"footprint n/a ({e})"
    return "footprint n/a"


def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip()) / 1024


def chat_ids(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    return tok.encode(text, add_special_tokens=False)


def greedy(model, ids, max_tokens, eos):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(mx.array(ids)[None], cache=cache)
    tok = int(mx.argmax(logits[0, -1]).item())
    t1 = time.perf_counter()
    out = [tok]
    while len(out) < max_tokens and tok not in eos:
        logits = model(mx.array([[tok]]), cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    t2 = time.perf_counter()
    return out, t1 - t0, t2 - t1


# ----------------------------------------------------------------------------------------
class SlotPool:
    def __init__(self, model_dir, P, threads, nlayers):
        self.P = P
        self.idx = {}  # (layer, proj, comp) -> (fd, base, per)
        self.shape = {}
        fds = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
            for name, v in hd.items():
                if name == "__metadata__" or ".switch_mlp." not in name:
                    continue
                l = int(name.split("layers.")[1].split(".")[0])
                proj, comp = name.split(".")[-2:]
                if path not in fds:
                    fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
                    fds[path] = fd
                o0, o1 = v["data_offsets"]
                self.idx[(l, proj, comp)] = (fds[path], 8 + n + o0, (o1 - o0) // v["shape"][0])
                self.shape[(proj, comp)] = (tuple(v["shape"][1:]), v["dtype"])
        self.arr, self.mv, self.per = {}, {}, {}
        for (proj, comp), (shape, dt) in self.shape.items():
            dtype = mx.uint32 if dt == "U32" else mx.uint16  # bf16 stored as u16, viewed at use
            a = mx.zeros((P, *shape), dtype=dtype); mx.eval(a)
            self.arr[(proj, comp)] = a
            self.mv[(proj, comp)] = memoryview(a).cast("B")
            self.per[(proj, comp)] = int(np.prod(shape)) * (4 if dt == "U32" else 2)
        self.slot_bytes = sum(self.per.values())
        self.io = cf.ThreadPoolExecutor(threads)            # prefetch (guesses)
        self.io_demand = cf.ThreadPoolExecutor(16)          # demand misses: never queued behind guesses
        self.bytes_read = 0

    def _read_expert(self, jobs):
        for fd, dst, off in jobs:
            os.preadv(fd, [dst], off)

    def read(self, layer, expert, slot, demand=False):
        """One task per expert (9 preads in one thread): ~9x fewer Python futures."""
        jobs = []
        for (proj, comp), per in self.per.items():
            fd, base, p = self.idx[(layer, proj, comp)]
            jobs.append((fd, self.mv[(proj, comp)][slot * per:(slot + 1) * per], base + expert * p))
        self.bytes_read += self.slot_bytes
        return [(self.io_demand if demand else self.io).submit(self._read_expert, jobs)]


class LES:
    """Slot bookkeeping, per-layer temporal cache and lookahead prefetch."""

    def __init__(self, pool, nlayers, prefetch_n, prefetch_n2=0):
        self.pool, self.L, self.n, self.n2 = pool, nlayers, prefetch_n, prefetch_n2
        reserve = 16 + prefetch_n + 2 * prefetch_n2
        self.q = max(0, (pool.P - reserve) // nlayers)
        self.where = {}          # (l, e) -> slot (data ready)
        self.pending = {}        # (l, e) -> (slot, futures)
        self.owner = [None] * pool.P
        self.cache = collections.defaultdict(list)   # l -> [(l,e)] retained
        self.free = collections.deque(range(pool.P))
        self.deferred = []       # slots to free after the next sync
        self.zombies = []        # (slot, futures) of cancelled prefetches still running
        self.stats = collections.Counter()

    # -- slot management
    def _reap(self):
        keep = []
        for slot, futs in self.zombies:
            if all(f.done() for f in futs):
                self.free.append(slot)
            else:
                keep.append((slot, futs))
        self.zombies = keep

    def _release(self, key):
        slot = self.where.pop(key)
        self.owner[slot] = None
        self.free.append(slot)

    def _acquire(self, avoid_layer):
        self._reap()
        if self.free:
            return self.free.popleft()
        # evict from the layer whose next use is farthest away: the most recently computed ones
        for back in range(1, self.L):
            l = (avoid_layer - back) % self.L
            if self.cache[l]:
                key = self.cache[l].pop()
                self._release(key)
                self.stats["evict"] += 1
                return self.free.popleft()
        return None

    def sync_point(self):
        """Called right after the GPU finished everything up to the current layer."""
        for slot in self.deferred:
            self.owner[slot] = None
            self.free.append(slot)
        self.deferred = []

    # -- prefetch / ensure
    def prefetch(self, l, experts):
        for e in experts:
            key = (l, e)
            if key in self.where or key in self.pending:
                continue
            if len(self.free) <= 4:   # never evict the cache for a guess
                self._reap()
                if len(self.free) <= 4:
                    self.stats["prefetch_skip"] += 1
                    continue
            slot = self.free.popleft()
            self.owner[slot] = key
            self.pending[key] = (slot, self.pool.read(l, e, slot))
            self.stats["prefetch_issued"] += 1

    def submit(self, l, experts):
        """Start demand reads for this layer's experts (non-blocking)."""
        waits, slots = [], {}
        for e in experts:
            key = (l, e)
            if key in self.where:
                slots[e] = self.where[key]; self.stats["hit"] += 1
            elif key in self.pending:
                slot, futs = self.pending.pop(key)
                waits += futs; slots[e] = slot; self.where[key] = slot
                self.stats["prefetch_hit"] += 1
            else:
                slot = self._acquire(l)
                if slot is None:
                    raise RuntimeError("slot pool exhausted; increase --slots")
                self.owner[slot] = key
                waits += self.pool.read(l, e, slot, demand=True); slots[e] = slot; self.where[key] = slot
                self.stats["miss"] += 1
        return waits, slots

    def wait(self, waits):
        t = time.perf_counter()
        cf.wait(waits)
        self.stats["wait_ms"] += (time.perf_counter() - t) * 1e3

    def ensure(self, l, experts):
        waits, slots = self.submit(l, experts)
        self.wait(waits)
        return slots

    def drop_pending(self, l):
        """Wrong guesses for layer l: cancel; slot is reused once the read finished."""
        for key in [k for k in self.pending if k[0] == l]:
            slot, futs = self.pending.pop(key)
            for f in futs:
                f.cancel()
            self.zombies.append((slot, futs)); self.owner[slot] = None
            self.stats["prefetch_wasted"] += 1

    def retain(self, l, ranked):
        """After layer l keep up to q experts: this token's (by router weight) first, then the
        previously cached ones (most recent first). The rest is freed after the next sync."""
        order, seen = [], set()
        for key in [(l, e) for e in ranked] + list(self.cache[l]):
            if key not in seen and key in self.where:
                seen.add(key); order.append(key)
        keep, drop = order[: self.q], order[self.q:]
        for key in drop:
            self.deferred.append(self.where.pop(key))
        self.cache[l] = keep


def install(model, model_dir, P, prefetch_n, threads, prefetch_n2=0):
    from mlx_lm.models import qwen3_moe as Q
    layers = model.model.layers
    NL = len(layers)
    pool = SlotPool(model_dir, P, threads, NL)
    les = LES(pool, NL, prefetch_n, prefetch_n2)
    for i, layer in enumerate(layers):
        sw = layer.mlp.switch_mlp
        for proj in PROJ:
            m = getattr(sw, proj)
            m.weight = pool.arr[(proj, "weight")]
            m.scales = mx.zeros((1,), dtype=mx.bfloat16)  # replaced by pool views per call
            m.biases = mx.zeros((1,), dtype=mx.bfloat16)
        layer.mlp._lid = i
        w0 = layer.post_attention_layernorm.weight
        nxt = []
        for ahead in (1, 2):
            if i + ahead < NL:
                w1 = layers[i + ahead].post_attention_layernorm.weight
                r = mx.where(mx.abs(w0) > 1e-12, w1 / w0, 0).astype(w0.dtype)
                nxt.append((i + ahead, layers[i + ahead].mlp.gate, r))
        layer.mlp._next = nxt

    def moe_call(self, x):
        lid = self._lid
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        ntok = x.size // x.shape[-1]
        preds = []
        if les.n and ntok <= 8:
            for (tl, g1, r), n in zip(self._next, (les.n, les.n2)):
                if n:
                    lg = g1(x * r)
                    preds.append((tl, mx.argpartition(lg, kth=-n, axis=-1)[..., -n:]))
        mx.eval(inds, scores, *[p for _, p in preds])
        les.sync_point()  # everything before this layer is computed -> deferred slots are safe
        inds_np = np.array(inds); scores_np = np.array(scores.astype(mx.float32))
        early = None
        # rank touched experts by total router weight (for retention)
        w = collections.Counter()
        for e, s in zip(inds_np.reshape(-1), scores_np.reshape(-1)):
            w[int(e)] += float(s)
        touched = [e for e, _ in w.most_common()]
        sw = self.switch_mlp
        for proj in PROJ:  # fresh bf16 views of the slot pool (cheap, lazy)
            m = getattr(sw, proj)
            m.scales = pool.arr[(proj, "scales")].view(mx.bfloat16)
            m.biases = pool.arr[(proj, "biases")].view(mx.bfloat16)
        G = les.pool.P - 32
        groups = [touched] if len(touched) <= G else [touched[i:i + G] for i in range(0, len(touched), G)]
        if len(groups) == 1:
            early = les.submit(lid, touched)     # demand reads first ...
        for tl, p in preds:                       # ... then guesses for the next layer
            les.prefetch(tl, np.unique(np.array(p)).tolist())
        y_total = None
        for group in groups:
            if early is not None:
                les.wait(early[0]); slots = early[1]
            else:
                slots = les.ensure(lid, group)
            lut = np.zeros(self.num_experts, dtype=np.uint32)
            mask = np.zeros(self.num_experts, dtype=bool)
            for e, s in slots.items():
                lut[e] = s; mask[e] = True
            sidx = mx.array(lut[inds_np])
            sc = scores if len(groups) == 1 else scores * mx.array(mask[inds_np]).astype(scores.dtype)
            y = sw(x, sidx)
            y = (y * sc[..., None]).sum(axis=-2).astype(y.dtype)
            y_total = y if y_total is None else y_total + y
            if len(groups) > 1:  # prefill with more experts than slots: compute, then free
                mx.eval(y_total)
                for e in group:
                    if (lid, e) in les.where:
                        les._release((lid, e))
        les.drop_pending(lid)
        if len(groups) == 1:
            les.retain(lid, touched)
        return y_total

    Q.Qwen3MoeSparseMoeBlock.__call__ = moe_call
    return les, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["reference", "run"])
    ap.add_argument("model_dir")
    ap.add_argument("ref")
    ap.add_argument("max_tokens", nargs="?", type=int, default=128)
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--prefetch2", type=int, default=0)
    ap.add_argument("--prompts", default="explain_en,code_py,chat_ru")
    a = ap.parse_args()
    from mlx_lm import load
    names = a.prompts.split(",")
    if a.mode == "reference":
        model, tok = load(a.model_dir)
        res = {}
        for name in names:
            ids = chat_ids(tok, PROMPTS[name])
            out, tp, td = greedy(model, ids, a.max_tokens, set(tok.eos_token_ids))
            res[name] = {"tokens": out, "decode_tok_s": round((len(out) - 1) / td, 2)}
            print(f"{name}: {len(out)} tokens, resident decode {res[name]['decode_tok_s']} tok/s", flush=True)
        json.dump(res, open(a.ref, "w"))
        return
    mx.set_cache_limit(64 * 2**20)
    model, tok = load(a.model_dir, lazy=True)
    les, pool = install(model, a.model_dir, a.slots, a.prefetch, a.threads, a.prefetch2)
    mx.eval(model.parameters())
    mx.reset_peak_memory()
    print(f"slots={a.slots} ({a.slots*pool.slot_bytes/2**30:.2f} GiB), per-layer cache q={les.q}, prefetch top-{a.prefetch}+{a.prefetch2}(2-ahead), "
          f"threads={a.threads}; MLX active after load {mx.get_active_memory()/2**30:.2f} GiB", flush=True)
    ref = json.load(open(a.ref))
    report = {}
    for name in names:
        ids = chat_ids(tok, PROMPTS[name])
        les.stats.clear(); b0 = pool.bytes_read
        out, tp, td = greedy(model, ids, a.max_tokens, set(tok.eos_token_ids))
        same = out == ref[name]["tokens"][: len(out)] and len(out) == len(ref[name]["tokens"])
        st = les.stats
        dec_tok = len(out) - 1
        r = {"identical_to_resident": same, "tokens": len(out), "prefill_s": round(tp, 2),
             "decode_tok_s": round(dec_tok / td, 2), "GB_read": round((pool.bytes_read - b0) / 1e9, 1),
             "hit": st["hit"], "prefetch_hit": st["prefetch_hit"], "miss": st["miss"],
             "prefetch_wasted": st["prefetch_wasted"], "prefetch_skip": st["prefetch_skip"],
             "evict": st["evict"], "io_wait_s": round(st["wait_ms"] / 1e3, 1)}
        report[name] = r
        print(f"{name}: {json.dumps(r)}", flush=True)
    peak = mx.get_peak_memory() / 2**30
    print(f"MLX peak memory {peak:.2f} GiB; process RSS {rss_mb()/1024:.2f} GiB; {footprint_mb()}", flush=True)
    report["_memory"] = {"mlx_peak_GiB": round(peak, 2), "rss_GiB": round(rss_mb() / 1024, 2), "footprint": footprint_mb()}
    os.makedirs("les_results", exist_ok=True)
    json.dump(report, open(f"les_results/v3_slots{a.slots}_pf{a.prefetch}_{a.prefetch2}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
