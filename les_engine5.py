"""LES engine v5: same method as v2, but the per-layer scheduler (slot bookkeeping, lookahead
prefetch, demand reads, waiting, per-layer cache) runs in native C++ (native/les_native.dylib):
one ctypes call per layer, reads via a C++ thread pool with preadv() straight into MLX slot memory.
Usage:
  python3 les_engine5.py <model_dir> <ref.json> [max_tokens] --slots P [--prefetch N] [--threads T]
"""
import argparse, collections, ctypes, fcntl, glob, json, os, struct, time
import numpy as np
import mlx.core as mx
from les_engine import PROMPTS, PROJ, chat_ids, greedy, footprint_mb, rss_mb

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "native", os.environ.get("LES_NATIVE_LIB", "les_native.dylib")))
P_ = ctypes.c_void_p; I = ctypes.c_int; I64 = ctypes.c_int64
lib.les_create.restype = P_; lib.les_create.argtypes = [I, I, I, I, I, I]
lib.les_set_comp.argtypes = [P_, I, P_, I64]
lib.les_set_src.argtypes = [P_, I, I, I, I64, I64]
lib.les_layer.restype = I; lib.les_layer.argtypes = [P_, I, P_, P_, I, P_, I, I, P_]
lib.les_ensure_group.restype = I; lib.les_ensure_group.argtypes = [P_, I, P_, I, P_]
lib.les_release_group.argtypes = [P_, I, P_, I]
lib.les_retain_group.argtypes = [P_, I, P_, I]
lib.les_stats.argtypes = [P_, P_]
lib.les_reset_stats.argtypes = [P_]
COMPS = [(p, c) for p in PROJ for c in ("weight", "scales", "biases")]


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Native:
    def __init__(self, model_dir, P, nlayers, nexp, prefetch_n, threads):
        self.P, self.n = P, prefetch_n
        reserve = 16 + prefetch_n
        self.q = max(0, (P - reserve) // nlayers)
        shapes, self.src = {}, {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
            for name, v in hd.items():
                if name == "__metadata__" or ".switch_mlp." not in name:
                    continue
                l = int(name.split("layers.")[1].split(".")[0]); proj, comp = name.split(".")[-2:]
                o0, o1 = v["data_offsets"]
                self.src[(l, proj, comp)] = (fd, 8 + n + o0, (o1 - o0) // v["shape"][0])
                shapes[(proj, comp)] = (tuple(v["shape"][1:]), v["dtype"])
        self.h = lib.les_create(P, nlayers, nexp, self.q, len(COMPS), threads)
        self.arr, self._keep = {}, []
        self.slot_bytes = 0
        for ci, key in enumerate(COMPS):
            shape, dt = shapes[key]
            a = mx.zeros((P, *shape), dtype=mx.uint32 if dt == "U32" else mx.uint16); mx.eval(a)
            self.arr[key] = a
            mv = memoryview(a).cast("B")
            buf = (ctypes.c_char * mv.nbytes).from_buffer(mv)
            self._keep += [mv, buf]
            per = mv.nbytes // P
            self.slot_bytes += per
            lib.les_set_comp(self.h, ci, ctypes.addressof(buf), per)
        for l in range(nlayers):
            for ci, (proj, comp) in enumerate(COMPS):
                fd, base, per = self.src[(l, proj, comp)]
                lib.les_set_src(self.h, l, ci, fd, base, per)
        self.out = np.zeros(1 << 16, dtype=np.int32)
        self.t = collections.Counter()

    def stats(self):
        v = np.zeros(9, dtype=np.int64); lib.les_stats(self.h, ptr(v))
        k = ["hit", "prefetch_hit", "miss", "prefetch_wasted", "prefetch_issued", "prefetch_skip", "evict", "bytes", "wait_us"]
        return dict(zip(k, v.tolist()))


def install(model, nat):
    from mlx_lm.models import qwen3_moe as Q
    layers = model.model.layers
    NL = len(layers)
    for i, layer in enumerate(layers):
        sw = layer.mlp.switch_mlp
        for proj in PROJ:
            m = getattr(sw, proj)
            m.weight = nat.arr[(proj, "weight")]
            m.scales = mx.zeros((1,), dtype=mx.bfloat16); m.biases = mx.zeros((1,), dtype=mx.bfloat16)
        layer.mlp._lid = i
        w0 = layer.post_attention_layernorm.weight
        if i + 1 < NL:
            w1 = layers[i + 1].post_attention_layernorm.weight
            r = mx.where(mx.abs(w0) > 1e-12, w1 / w0, 0).astype(w0.dtype)
            layer.mlp._next = (layers[i + 1].mlp.gate, r)
        else:
            layer.mlp._next = None
    empty = np.zeros(1, dtype=np.int32)

    def moe_call(self, x):
        lid = self._lid
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        ntok = x.size // x.shape[-1]
        ii = inds.astype(mx.int32); sc32 = scores.astype(mx.float32)
        decode = ntok <= 8
        pp = None
        if decode and nat.n and self._next is not None:
            g1, r = self._next
            pp = mx.argpartition(g1(x * r), kth=-nat.n, axis=-1)[..., -nat.n:].astype(mx.int32)
            mx.eval(ii, sc32, pp)
        else:
            mx.eval(ii, sc32)
        ii_np = np.frombuffer(memoryview(ii), dtype=np.int32)
        sw = self.switch_mlp
        for proj in PROJ:
            m = getattr(sw, proj)
            m.scales = nat.arr[(proj, "scales")].view(mx.bfloat16)
            m.biases = nat.arr[(proj, "biases")].view(mx.bfloat16)
        nk = ii_np.size
        if decode:
            sc_np = np.frombuffer(memoryview(sc32), dtype=np.float32)
            if pp is not None:
                pp_np = np.frombuffer(memoryview(pp), dtype=np.int32)
                rc = lib.les_layer(nat.h, lid, ptr(ii_np), ptr(sc_np), nk, ptr(pp_np), pp_np.size, lid + 1, ptr(nat.out))
            else:
                rc = lib.les_layer(nat.h, lid, ptr(ii_np), ptr(sc_np), nk, ptr(empty), 0, -1, ptr(nat.out))
            if rc != 0:
                raise RuntimeError("slot pool exhausted; increase --slots")
            sidx = mx.array(nat.out[:nk].view(np.uint32)).reshape(inds.shape)
            y = sw(x, sidx)
            return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        # prefill: experts in groups that fit the pool, released after use
        # rank touched experts by total router weight (most important kept in cache)
        sc_np = np.frombuffer(memoryview(sc32), dtype=np.float32)
        wsum = np.bincount(ii_np, weights=sc_np, minlength=self.num_experts)
        touched = np.nonzero(wsum)[0]
        touched = touched[np.argsort(-wsum[touched])].astype(np.int32)
        G = max(8, nat.P - 32)
        single = touched.size <= G
        y_total = None
        for g0 in range(0, touched.size, G):
            grp = np.ascontiguousarray(touched[g0:g0 + G])
            gs = np.zeros(grp.size, dtype=np.int32)
            if lib.les_ensure_group(nat.h, lid, ptr(grp), grp.size, ptr(gs)) != 0:
                raise RuntimeError("slot pool exhausted during prefill")
            lut = np.zeros(self.num_experts, dtype=np.uint32); mask = np.zeros(self.num_experts, dtype=bool)
            lut[grp] = gs; mask[grp] = True
            idx = ii_np.reshape(inds.shape)
            sidx = mx.array(lut[idx])
            sc = scores * mx.array(mask[idx]).astype(scores.dtype)
            y = sw(x, sidx)
            y = (y * sc[..., None]).sum(axis=-2).astype(y.dtype)
            y_total = y if y_total is None else y_total + y
            mx.eval(y_total)
            if single:
                lib.les_retain_group(nat.h, lid, ptr(grp), grp.size)
            else:
                lib.les_release_group(nat.h, lid, ptr(grp), grp.size)
        return y_total

    Q.Qwen3MoeSparseMoeBlock.__call__ = moe_call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("ref")
    ap.add_argument("max_tokens", nargs="?", type=int, default=128)
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--prompts", default="explain_en,code_py,chat_ru")
    a = ap.parse_args()
    from mlx_lm import load
    mx.set_cache_limit(64 * 2**20)
    model, tok = load(a.model_dir, lazy=True)
    L = len(model.model.layers); E = model.model.layers[0].mlp.num_experts
    nat = Native(a.model_dir, a.slots, L, E, a.prefetch, a.threads)
    install(model, nat)
    mx.eval(model.parameters())
    mx.reset_peak_memory()
    print(f"[native] slots={a.slots} ({a.slots*nat.slot_bytes/2**30:.2f} GiB), q={nat.q}, prefetch top-{a.prefetch}, "
          f"threads={a.threads}; MLX active {mx.get_active_memory()/2**30:.2f} GiB", flush=True)
    ref = json.load(open(a.ref))
    report = {}
    for name in a.prompts.split(","):
        ids = chat_ids(tok, PROMPTS[name])
        lib.les_reset_stats(nat.h)
        out, tp, td = greedy(model, ids, a.max_tokens, set(tok.eos_token_ids))
        st = nat.stats()
        same = out == ref[name]["tokens"]
        r = {"identical_to_resident": same, "tokens": len(out), "prefill_s": round(tp, 2),
             "decode_tok_s": round((len(out) - 1) / td, 2), "GB_read": round(st["bytes"] / 1e9, 1),
             "hit": st["hit"], "prefetch_hit": st["prefetch_hit"], "miss": st["miss"],
             "prefetch_wasted": st["prefetch_wasted"], "evict": st["evict"], "io_wait_s": round(st["wait_us"] / 1e6, 1)}
        report[name] = r
        print(f"{name}: {json.dumps(r)}", flush=True)
    peak = mx.get_peak_memory() / 2**30
    fp = footprint_mb()
    print(f"MLX peak memory {peak:.2f} GiB; process RSS {rss_mb()/1024:.2f} GiB; {fp}", flush=True)
    report["_memory"] = {"mlx_peak_GiB": round(peak, 2), "footprint": fp}
    os.makedirs("les_results", exist_ok=True)
    tag = os.environ.get("LES_NATIVE_LIB", "les_native.dylib").replace(".dylib", "")
    json.dump(report, open(f"les_results/v5_{tag}_slots{a.slots}_pf{a.prefetch}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
