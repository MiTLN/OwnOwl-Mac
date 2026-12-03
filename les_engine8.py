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
HAS_PF = hasattr(lib, "les_prefetch")
if HAS_PF:
    lib.les_prefetch.argtypes = [P_, I, P_, I]
EMBED_SSD = os.environ.get("LES_EMBED_SSD", "1") == "1"
OVERHEAD_GB = float(os.environ.get("LES_OVERHEAD_GB", "0.6"))
PF_MINP = float(os.environ.get("LES_PF_MINP", "0"))  # prefetch only predicted experts with router prob >= this
PF_KEEP = int(os.environ.get("LES_PF_KEEP", "2"))      # ...but always at least this many (most confident)
_pw = os.environ.get("LES_PF_WIDE", "0:8").split(":")  # "<layers>:<n>": decode prefetch top-n for layers < given
PF_WIDE_L, PF_WIDE_N = int(_pw[0]), int(_pw[1])
REFERENCE = os.environ.get("LES_REFERENCE") == "1"
EXACT_SORTED = os.environ.get("LES_EXACT_SORTED", "1") == "1"
PREFILL_PF = HAS_PF and os.environ.get("LES_PREFILL_PREFETCH", "1") == "1"
TRACE = [] if os.environ.get("LES_TRACE") else None
PROF = collections.Counter() if os.environ.get("LES_PROF") else None
VERIFY_LAYERS = set(int(v) for v in os.environ.get("LES_VERIFY", "").split(",") if v)
PFSTAT = collections.Counter()
VERIFY_ORIG, VSTAT = {}, collections.Counter(checked=0, equal=0); VSTAT["max_abs"] = 0.0
DUMP = os.environ.get("LES_DUMP")
_T = {"last": None}  # decode routing trace: (layer, inds, scores, pred)
lib.les_stats.argtypes = [P_, P_]
lib.les_reset_stats.argtypes = [P_]
if hasattr(lib, "les_stats2"):
    lib.les_stats2.argtypes = [P_, P_]
COMPS = [(p, c) for p in PROJ for c in ("weight", "scales", "biases")]  # replaced per model in Native()
DTYPES = {"U32": mx.uint32, "U8": mx.uint8, "BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
HAS_SRC2 = hasattr(lib, "les_set_src2")
if HAS_SRC2:
    lib.les_set_src2.argtypes = [P_, I, I, I, I64, I64, I64]


def is_expert_tensor(name):
    return ".switch_mlp." in name or ".mlp.experts." in name


def moe_layer_offset(model_dir):
    lo = None
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        for name in hd:
            if name != "__metadata__" and is_expert_tensor(name):
                l = int(name.split("layers.")[1].split(".")[0]); lo = l if lo is None else min(lo, l)
    return lo or 0


EMB_NAMES = ("embed_tokens", "word_embeddings")


def n_experts(mlp):
    a = getattr(mlp, "args", None) or getattr(mlp, "config", None)
    return (getattr(mlp, "num_experts", None) or getattr(mlp, "num_local_experts", None)
            or getattr(a, "num_experts", None) or a.n_routed_experts)


def top_k(mlp):
    return getattr(mlp, "top_k", None) or mlp.num_experts_per_tok


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


ELASTIC = hasattr(lib, "les_create_elastic")
if ELASTIC:
    lib.les_create_elastic.restype = P_; lib.les_create_elastic.argtypes = [I, I, I, I, I, I, I]
    lib.les_set_ext.argtypes = [P_, I, P_]
    lib.les_resize.argtypes = [P_, I, I]


class Native:
    def __init__(self, model_dir, P, nlayers, nexp, prefetch_n, threads, ext_max=0):
        """P base slots (always allocated); up to ext_max extra slots in an elastic extension pool
        that is allocated / freed with set_ext() as the context reserve allows."""
        self.P, self.n = P, prefetch_n
        self.Pb, self.ext_max, self.ext_n, self.ext = P, (ext_max if ELASTIC else 0), 0, {}
        self.nlayers = nlayers
        reserve = 16 + prefetch_n
        self.reserve = reserve
        self.q = max(0, (P - reserve) // nlayers)
        shapes, self.src, self.orig_src = {}, {}, {}
        self.l0 = moe_layer_offset(model_dir)  # checkpoint layer index of the first MoE layer
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
            for name, v in hd.items():
                if name == "__metadata__" or not is_expert_tensor(name):
                    continue
                l = int(name.split("layers.")[1].split(".")[0]) - self.l0; proj, comp = name.split(".")[-2:]
                o0, o1 = v["data_offsets"]
                per = (o1 - o0) // v["shape"][0]
                self.src[(l, proj, comp)] = (fd, 8 + n + o0, per, per)
                self.orig_src[(l, proj, comp)] = (path, 8 + n + o0, o1 - o0, tuple(v["shape"]), v["dtype"])
                shapes[(proj, comp)] = (tuple(v["shape"][1:]), v["dtype"])
        # expert components of this model, fixed order (Qwen: weight/scales/biases; gpt-oss MXFP4: weight/scales/bias)
        global COMPS
        COMPS = [(p, c) for p in PROJ for c in ("weight", "scales", "biases", "bias") if (p, c) in shapes]
        pack = os.environ.get("LES_PACK")
        if pack:  # page-aligned expert pack: F_NOCACHE then really bypasses the page cache
            idx = json.load(open(os.path.join(pack, "index.json"))); fds = {}
            for k, ent in idx.items():
                fn, base, stride = ent[0], ent[1], ent[2]
                ln = ent[4] if len(ent) > 4 else stride
                if fn not in fds:
                    fds[fn] = os.open(os.path.join(pack, fn), os.O_RDONLY); fcntl.fcntl(fds[fn], 48, 1)
                l, proj, comp = k.split("|")
                assert base % 16384 == 0 and stride % 16384 == 0, k
                self.src[(int(l) - self.l0, proj, comp)] = (fds[fn], base, stride, ln)
            print(f"[pack] experts from aligned pack {pack} ({len(idx)} tensors)", flush=True)
        if self.ext_max:
            self.h = lib.les_create_elastic(P, P + self.ext_max, nlayers, nexp, self.q, len(COMPS), threads)
        else:
            self.h = lib.les_create(P, nlayers, nexp, self.q, len(COMPS), threads)
        self.shapes = shapes
        if hasattr(lib, "les_set_policy"):  # cache retention: decayed frequency, keep read-but-unused prefetches
            lib.les_set_policy.argtypes = [P_, ctypes.c_float, I]
            lib.les_set_policy(self.h, float(os.environ.get("LES_DECAY", "0.9")), int(os.environ.get("LES_KEEP_UNUSED", "1")))
        self.arr, self._keep = {}, []
        self.slot_bytes = 0
        for ci, key in enumerate(COMPS):
            shape, dt = shapes[key]
            # scales/biases pools are real bfloat16 arrays: no per-layer .view() (it copied the whole pool)
            a = mx.zeros((P, *shape), dtype=DTYPES[dt]); mx.eval(a)
            self.arr[key] = a
            mv = memoryview(a)
            buf = (ctypes.c_char * mv.nbytes).from_buffer(mv)
            self._keep += [mv, buf]
            per = mv.nbytes // P
            if (ctypes.addressof(buf) % 16384 or per % 16384) and not HAS_SRC2:
                print(f"[warn] slot pool {key} not page aligned (addr%16K={ctypes.addressof(buf)%16384}, per%16K={per%16384}): reads may be cached", flush=True)
            self.slot_bytes += per
            lib.les_set_comp(self.h, ci, ctypes.addressof(buf), per)
        for l in range(nlayers):
            for ci, (proj, comp) in enumerate(COMPS):
                fd, base, stride, ln = self.src[(l, proj, comp)]
                if HAS_SRC2:
                    lib.les_set_src2(self.h, l, ci, fd, base, stride, ln)
                else:
                    assert stride == ln, "unaligned expert stride needs les_native7+"
                    lib.les_set_src(self.h, l, ci, fd, base, stride)
        self.out = np.zeros(1 << 16, dtype=np.int32)
        self.t = collections.Counter()
        self.resizes = 0

    def set_ext(self, n):
        """Resize the elastic extension to n slots (0..ext_max). Its cached experts are dropped and its
        memory is really returned (MLX/Metal pages do not shrink with madvise, so the array is freed)."""
        n = max(0, min(int(n), self.ext_max))
        if n == self.ext_n:
            return False
        q_b = max(0, (self.Pb - self.reserve) // self.nlayers)
        import gc
        import les_metrics as M
        fp0 = M.rusage().get("phys_footprint", 0)
        old_bytes = self.ext_n * self.slot_bytes
        lib.les_resize(self.h, self.Pb, q_b)  # waits for in-flight reads, forgets every extension slot
        mx.synchronize()
        self.ext, self._keep_ext = {}, []
        self.ext_n, self.P, self.q = 0, self.Pb, q_b
        gc.collect(); mx.clear_cache()
        # Metal may return the freed pages a little later: never allocate the new extension on top of the old one
        t0 = time.perf_counter()
        while old_bytes and M.rusage().get("phys_footprint", 0) > fp0 - 0.9 * old_bytes and time.perf_counter() - t0 < 3.0:
            time.sleep(0.01)
        fp1 = M.rusage().get("phys_footprint", 0)
        if n:
            keep = []
            for ci, key in enumerate(COMPS):
                shape, dt = self.shapes[key]
                a = mx.zeros((n, *shape), dtype=DTYPES[dt]); mx.eval(a)
                mv = memoryview(a); buf = (ctypes.c_char * mv.nbytes).from_buffer(mv)
                keep += [mv, buf]
                self.ext[key] = a
                lib.les_set_ext(self.h, ci, ctypes.addressof(buf))
            self._keep_ext = keep
            self.q = max(0, (self.Pb + n - self.reserve) // self.nlayers)
            lib.les_resize(self.h, self.Pb + n, self.q)
            self.ext_n, self.P = n, self.Pb + n
        self.resizes += 1
        if os.environ.get("LES_ELASTIC_LOG", "0") == "1":
            print(f"[elastic] ext {old_bytes // max(1, self.slot_bytes)} -> {n} slots; footprint {fp0/2**30:.3f} -> "
                  f"{fp1/2**30:.3f} (freed, {time.perf_counter()-t0:.2f}s) -> {M.rusage().get('phys_footprint',0)/2**30:.3f} GiB", flush=True)
        return True

    def stats(self):
        v = np.zeros(9, dtype=np.int64); lib.les_stats(self.h, ptr(v))
        k = ["hit", "prefetch_hit", "miss", "prefetch_wasted", "prefetch_issued", "prefetch_skip", "evict", "bytes", "wait_us"]
        d = dict(zip(k, v.tolist()))
        if hasattr(lib, "les_stats2"):
            w = np.zeros(2, dtype=np.int64); lib.les_stats2(self.h, ptr(w))
            d["read_bytes"], d["cancelled_jobs"] = w.tolist()
        if hasattr(lib, "les_stats3"):
            lib.les_stats3.argtypes = [P_, P_]
            w = np.zeros(2 + self.nlayers, dtype=np.int64); lib.les_stats3(self.h, ptr(w))
            d["ssd_busy_us"], d["ssd_full_us"] = int(w[0]), int(w[1])
            self.wait_layer = w[2:].copy()
        return d


class SSDEmbedding:
    """Token embedding (quantized or bf16) read row-by-row from the checkpoint on SSD (not kept in RAM).
    Produces exactly what nn.QuantizedEmbedding would: dequantize(weight[x], scales[x], biases[x])."""

    def __init__(self, model_dir, prefix, group_size, bits, mode):
        self.gs, self.bits, self.mode = group_size, bits, mode
        self.src = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
            for comp in ("weight", "scales", "biases"):
                v = hd.get(f"{prefix}.{comp}")
                if v is not None:
                    fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)
                    row = (v["data_offsets"][1] - v["data_offsets"][0]) // v["shape"][0]
                    self.src[comp] = (fd, 8 + n + v["data_offsets"][0], row, v["shape"][1:], v["dtype"])
        self.nbytes = sum(r * 0 for r in [0])

    def _rows(self, comp, ids):
        fd, base, row, shape, dt = self.src[comp]
        buf = bytearray(row * len(ids))
        mv = memoryview(buf)
        for i, t in enumerate(ids):
            os.preadv(fd, [mv[i * row:(i + 1) * row]], base + int(t) * row)
        if dt == "U32":
            return mx.array(np.frombuffer(buf, dtype=np.uint32).reshape(len(ids), *shape))
        return mx.array(np.frombuffer(buf, dtype=np.uint16).reshape(len(ids), *shape)).view(mx.bfloat16)

    def __call__(self, x):
        ids = np.array(x).reshape(-1).tolist()
        w = self._rows("weight", ids)
        if "scales" not in self.src:  # unquantized (bf16) table: exactly nn.Embedding's weight[x]
            return w.reshape(*x.shape, w.shape[-1])
        sc = self._rows("scales", ids)
        b = self._rows("biases", ids) if "biases" in self.src else None
        out = mx.dequantize(w, scales=sc, biases=b, group_size=self.gs, bits=self.bits, mode=self.mode)
        return out.reshape(*x.shape, out.shape[-1])


def offload_embedding(model, model_dir):
    inner = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model.language_model.model
    ename = next((e for e in EMB_NAMES if hasattr(inner, e)), None)
    if ename is None:
        return False
    args = getattr(model, "args", None) or getattr(model.language_model, "args", None)
    if getattr(args, "tie_word_embeddings", False):
        return False  # embedding doubles as lm_head: must stay in RAM
    emb = getattr(inner, ename)
    quantized = hasattr(emb, "scales")
    if not quantized and not (type(emb).__name__ == "Embedding" and emb.weight.dtype == mx.bfloat16):
        return False
    prefix = None
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        for name in hd:
            if name.endswith(f"{ename}.weight") and "vision" not in name and "mtp" not in name:
                prefix = name[: -len(".weight")]
    if prefix is None:
        return False
    ssd = SSDEmbedding(model_dir, prefix, getattr(emb, "group_size", 0), getattr(emb, "bits", 16), getattr(emb, "mode", "affine"))
    if "weight" not in ssd.src:
        return False
    if ename in inner:
        del inner[ename]  # drop the lazy in-RAM table so it is never loaded
    object.__setattr__(inner, ename, ssd)
    return True


def read_orig(nat, l, proj, comp):
    path, off, nb, shape, dt = nat.orig_src[(l, proj, comp)]
    buf = np.empty(nb, dtype=np.uint8)
    with open(path, "rb", buffering=0) as f:
        f.seek(off); f.readinto(memoryview(buf))
    np_dt = {"U32": np.uint32, "U8": np.uint8, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dt]
    a = mx.array(buf.view(np_dt).reshape(shape))
    return a.view(mx.bfloat16) if dt == "BF16" else a


def experts_of(mlp):
    return mlp.switch_mlp if hasattr(mlp, "switch_mlp") else mlp.experts


def router_of(mlp):
    return mlp.gate if hasattr(mlp, "switch_mlp") else mlp.router


def all_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    return model.language_model.model.layers


def get_layers(model):
    """MoE layers only (Ling/Bailing: the first layer(s) are dense MLPs and stay untouched)."""
    return [l for l in all_layers(model) if hasattr(l.mlp, "switch_mlp") or hasattr(l.mlp, "experts")]


def install(model, nat):
    layers = get_layers(model)
    moe_cls = type(layers[0].mlp)
    has_shared = hasattr(layers[0].mlp, "shared_expert")
    # gate returns (inds, scores) itself: Bailing (Ling) and DeepSeek-V3 (GigaChat 3); both add shared_experts(x)
    bailing = hasattr(layers[0].mlp, "shared_experts") and (
        hasattr(layers[0].mlp.gate, "gate_proj") or hasattr(layers[0].mlp.gate, "e_score_correction_bias"))
    gpt_oss = hasattr(layers[0].mlp, "router") and hasattr(layers[0].mlp, "experts")
    CN = sorted(set(c for _, c in COMPS), key=["weight", "scales", "biases", "bias"].index)
    NL = len(layers)
    orig_call = moe_cls.__call__
    for i, layer in enumerate(layers):
        sw = experts_of(layer.mlp)
        if i in VERIFY_LAYERS:  # keep the checkpoint's own expert tensors for a bit-exact reference
            VERIFY_ORIG[i] = {proj: {c: getattr(getattr(sw, proj), c) for c in CN} for proj in PROJ}
            mx.eval([v for d in VERIFY_ORIG[i].values() for v in d.values()])
        for proj in PROJ:
            m = getattr(sw, proj)
            for c in CN:
                setattr(m, c, nat.arr[(proj, c)])
        layer.mlp._lid = i
        layer.mlp._E = n_experts(layer.mlp)
        layer.mlp._k = top_k(layer.mlp)
        w0 = layer.post_attention_layernorm.weight
        if i + 1 < NL:
            w1 = layers[i + 1].post_attention_layernorm.weight
            r = mx.where(mx.abs(w0) > 1e-12, w1 / w0, 0).astype(w0.dtype)
            layer.mlp._next = (router_of(layers[i + 1].mlp), r)
        else:
            layer.mlp._next = None
    empty = np.zeros(1, dtype=np.int32)

    def sw_ext(sw, x, idx):  # the same SwitchGLU on the extension pool
        saved = []
        for proj in PROJ:
            m = getattr(sw, proj)
            saved.append((m, {c: getattr(m, c) for c in CN}))
            for c in CN:
                setattr(m, c, nat.ext[(proj, c)])
        try:
            return sw(x, idx)
        finally:
            for m, d in saved:
                for c, v in d.items():
                    setattr(m, c, v)

    def sw2(sw, x, slots_np, shape):
        """Expert MLP for global slot ids that may lie in the base pool or in the extension.
        Each (token, k) row is computed by the same kernel on the same bytes, only the rows are
        routed to the pool that holds their expert, so the result is bit-identical."""
        slots_np = np.asarray(slots_np).reshape(-1).astype(np.int64)
        if not nat.ext_n or slots_np.max() < nat.Pb:
            return sw(x, mx.array(slots_np.astype(np.uint32).reshape(shape)))
        isB = slots_np >= nat.Pb
        if x.size // x.shape[-1] == 1:  # one token: each pool computes only its own rows
            ia, ib = np.nonzero(~isB)[0], np.nonzero(isB)[0]
            lead = tuple(shape[:-1])
            parts = []
            if ia.size:
                parts.append(sw(x, mx.array(slots_np[ia].astype(np.uint32).reshape(*lead, ia.size))))
            parts.append(sw_ext(sw, x, mx.array((slots_np[ib] - nat.Pb).astype(np.uint32).reshape(*lead, ib.size))))
            y = mx.concatenate(parts, axis=-2) if len(parts) > 1 else parts[0]
            perm = np.argsort(np.concatenate([ia, ib]), kind="stable").astype(np.int32)
            return mx.take(y, mx.array(perm), axis=-2)
        a = np.where(isB, 0, slots_np).astype(np.uint32).reshape(shape)
        b = np.where(isB, slots_np - nat.Pb, 0).astype(np.uint32).reshape(shape)
        ya, yb = sw(x, mx.array(a)), sw_ext(sw, x, mx.array(b))
        return mx.where(mx.array(isB.reshape(shape))[..., None], yb, ya)

    def pool_arrays(slot):  # (base or extension arrays, local slot id)
        if slot < nat.Pb:
            return nat.arr, slot
        return nat.ext, slot - nat.Pb

    def lin(m, x, idx, srt, arrs, proj):
        y = mx.gather_qmm(x, arrs[(proj, "weight")], arrs[(proj, "scales")], arrs.get((proj, "biases")),
                          rhs_indices=idx, transpose=True, group_size=m.group_size, bits=m.bits, mode=m.mode,
                          global_scale=getattr(m, "global_scale", None), sorted_indices=srt)
        if (proj, "bias") in arrs:
            y = y + mx.expand_dims(arrs[(proj, "bias")][idx], -2)
        return y

    def mlp_rows(sw, xr, idx, srt, arrs):
        up = lin(sw.up_proj, xr, idx, srt, arrs, "up_proj")
        gate = lin(sw.gate_proj, xr, idx, srt, arrs, "gate_proj")
        return lin(sw.down_proj, sw.activation(up, gate), idx, srt, arrs, "down_proj")

    def sw_exact(sw, x, slots_np, shape, E_orig):
        """SwitchGLU of the sorted (>= 64 rows) path, bit-identical to mlx-lm on the original E_orig-expert
        tensors although the experts sit in a slot pool of another size. MLX picks its matmul kernel by
        rows/experts (gather_qmm_rhs when sorted, B >= 16 and B // E >= 4); the original's choice is
        reproduced: rhs -> one call per expert on a 1-expert view of the pool (>= 16 rows); else -> plain
        gather_qmm (sorted_indices=False) per pool. Row results do not depend on the other rows."""
        slots_np = np.asarray(slots_np).reshape(-1).astype(np.int64)
        B, k = slots_np.size, shape[-1]
        H = x.shape[-1]
        xf = x.reshape(-1, H)
        tok = np.arange(B) // k                      # row r belongs to token r // k
        rhs = B >= 16 and B // E_orig >= 4
        pieces, rows_order = [], []
        if rhs:
            for sl in np.unique(slots_np):
                rows = np.nonzero(slots_np == sl)[0]
                n = rows.size; pad = max(16, n)
                rr = rows if pad == n else np.concatenate([rows, np.full(pad - n, rows[0])])
                arrs, loc = pool_arrays(int(sl))
                view = {kk: v[loc:loc + 1] for kk, v in arrs.items()}
                xr = xf[mx.array(tok[rr].astype(np.int32))][:, None, :]
                y = mlp_rows(sw, xr, mx.zeros((pad,), dtype=mx.uint32), True, view)
                pieces.append(y[:n] if pad != n else y); rows_order.append(rows)
        else:
            inB = slots_np >= nat.Pb
            for sel, arrs, off in ((~inB, nat.arr, 0), (inB, nat.ext, nat.Pb)):
                rows = np.nonzero(sel)[0]
                if not rows.size:
                    continue
                xr = xf[mx.array(tok[rows].astype(np.int32))][:, None, :]
                idx = mx.array((slots_np[rows] - off).astype(np.uint32))
                pieces.append(mlp_rows(sw, xr, idx, False, arrs)); rows_order.append(rows)
        y = mx.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
        inv = np.argsort(np.concatenate(rows_order), kind="stable").astype(np.int32)
        y = y[mx.array(inv)]                          # (B, 1, O) in original row order
        return y.reshape(*shape, y.shape[-1])

    def moe_call(self, x):
        lid = self._lid
        k = self._k
        if bailing:  # exactly BailingMoeGate: sigmoid + bias, group-limited top-k, scaled weights
            inds, scores = self.gate(x)
        elif gpt_oss:  # exactly gpt_oss.MLPBlock: top-k of router logits, softmax over the k chosen
            g = self.router(x)
            inds = mx.stop_gradient(mx.argpartition(g, kth=-k, axis=-1)[..., -k:])
            scores = mx.softmax(mx.take_along_axis(g, inds, axis=-1), axis=-1, precise=True)
        else:
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        ntok = x.size // x.shape[-1]
        ii = inds.astype(mx.int32); sc32 = scores.astype(mx.float32)
        decode = ntok <= 8
        pp = None
        if nat.n and self._next is not None and (decode or PREFILL_PF):
            g1, r = self._next
            if bailing and hasattr(g1, "e_score_correction_bias"):  # DeepSeek-V3 MoEGate (prediction only)
                lg1 = mx.sigmoid(((x * r) @ g1.weight.T).astype(mx.float32)) + g1.e_score_correction_bias
            elif bailing:  # prediction only (never changes results): the next gate's biased sigmoid scores
                lg1 = mx.sigmoid(g1.gate_proj(x * r).astype(mx.float32))
                if g1.expert_bias is not None:
                    lg1 = lg1 + g1.expert_bias
            else:
                lg1 = g1(x * r)
            npf = PF_WIDE_N if (decode and lid + 1 < PF_WIDE_L) else nat.n  # wider lookahead where routing is diffuse
            pp = mx.argpartition(lg1, kth=-npf, axis=-1)[..., -npf:].astype(mx.int32)
            pq = mx.take_along_axis(mx.softmax(lg1.astype(mx.float32), axis=-1), pp, axis=-1) if (PF_MINP and decode) else None
            _t0 = time.perf_counter()
            if pq is not None:
                mx.eval(ii, sc32, pp, pq)
            else:
                mx.eval(ii, sc32, pp)
        else:
            _t0 = time.perf_counter()
            mx.eval(ii, sc32)
        if PROF is not None and ntok <= 8:
            _t1 = time.perf_counter()
            PROF["gpu_wait_ms"] += (_t1 - _t0) * 1e3
            if _T["last"] is not None:
                PROF["host_between_ms"] += (_t0 - _T["last"]) * 1e3
            PROF["layers"] += 1
        ii_np = np.frombuffer(memoryview(ii), dtype=np.int32)
        sw = experts_of(self)
        for proj in PROJ:
            m = getattr(sw, proj)
            pass
        nk = ii_np.size
        if decode:
            sc_np = np.frombuffer(memoryview(sc32), dtype=np.float32)
            if pp is not None:
                pp_np = np.frombuffer(memoryview(pp), dtype=np.int32)
                if pq is not None:  # confidence filter: skip unlikely predictions to save SSD bandwidth
                    pq_np = np.frombuffer(memoryview(pq), dtype=np.float32)
                    order = np.argsort(-pq_np)
                    keep = order[(pq_np[order] >= PF_MINP) | (np.arange(order.size) < PF_KEEP)]
                    pp_np = np.ascontiguousarray(pp_np[keep])
                    PFSTAT["pred"] += order.size; PFSTAT["kept"] += keep.size
                rc = lib.les_layer(nat.h, lid, ptr(ii_np), ptr(sc_np), nk, ptr(pp_np), pp_np.size, lid + 1, ptr(nat.out))
            else:
                rc = lib.les_layer(nat.h, lid, ptr(ii_np), ptr(sc_np), nk, ptr(empty), 0, -1, ptr(nat.out))
            if rc != 0:
                raise RuntimeError("slot pool exhausted; increase --slots")
            if TRACE is not None:
                TRACE.append((lid, ii_np.copy(), sc_np.copy(), pp_np.copy() if pp is not None else None))
            y = sw2(sw, x, nat.out[:nk], inds.shape)
            out = finish(self, x, y, scores)
            if lid in VERIFY_ORIG:  # reference: original block code + original weights, same input
                saved = {proj: {c: getattr(getattr(sw, proj), c) for c in CN} for proj in PROJ}
                for proj in PROJ:
                    for c, v in VERIFY_ORIG[lid][proj].items():
                        setattr(getattr(sw, proj), c, v)
                ref = orig_call(self, x)
                for proj in PROJ:
                    for c, v in saved[proj].items():
                        setattr(getattr(sw, proj), c, v)
                eq = bool(mx.array_equal(ref, out).item())
                VSTAT["checked"] += 1; VSTAT["equal"] += int(eq)
                VSTAT["max_abs"] = max(VSTAT["max_abs"], float(mx.max(mx.abs(ref.astype(mx.float32) - out.astype(mx.float32))).item()))
            if PROF is not None:
                _T["last"] = time.perf_counter()
                PROF["in_layer_ms"] += (_T["last"] - _t1) * 1e3
            return out
        # prefill: experts in groups that fit the pool, released after use
        # rank touched experts by total router weight (most important kept in cache)
        sc_np = np.frombuffer(memoryview(sc32), dtype=np.float32)
        wsum = np.bincount(ii_np, weights=sc_np, minlength=self._E)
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
            if g0 == 0 and pp is not None and single:
                # lookahead: next layer's predicted experts, most frequent first, read during this layer's compute
                pv = np.frombuffer(memoryview(pp), dtype=np.int32)
                cnt = np.bincount(pv, minlength=self._E)
                order = np.nonzero(cnt)[0]
                order = order[np.argsort(-cnt[order])].astype(np.int32)
                lib.les_prefetch(nat.h, lid + 1, ptr(order), order.size)
            lut = np.zeros(self._E, dtype=np.uint32); mask = np.zeros(self._E, dtype=bool)
            lut[grp] = gs; mask[grp] = True
            idx = ii_np.reshape(inds.shape)
            sc = scores * mx.array(mask[idx]).astype(scores.dtype)
            if idx.size >= 64 and EXACT_SORTED:  # the path where mlx-lm sorts rows: kernel choice must match
                y = sw_exact(sw, x, lut[idx], inds.shape, self._E)
            else:
                y = sw2(sw, x, lut[idx], inds.shape)
            y = (y * sc[..., None]).sum(axis=-2)
            if not has_shared:
                y = y.astype(x.dtype)
            y_total = y if y_total is None else y_total + y
            mx.eval(y_total)
            if single:
                lib.les_retain_group(nat.h, lid, ptr(grp), grp.size)
            else:
                lib.les_release_group(nat.h, lid, ptr(grp), grp.size)
        if has_shared:
            y_total = y_total + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        elif bailing and self.shared_experts is not None:
            y_total = y_total + self.shared_experts(x)
        if lid in VERIFY_ORIG:  # prefill path too: original block code + original weights, same input
            saved = {proj: {c: getattr(getattr(sw, proj), c) for c in CN} for proj in PROJ}
            for proj in PROJ:
                for c, v in VERIFY_ORIG[lid][proj].items():
                    setattr(getattr(sw, proj), c, v)
            ref = orig_call(self, x)
            for proj in PROJ:
                for c, v in saved[proj].items():
                    setattr(getattr(sw, proj), c, v)
            eq = bool(mx.array_equal(ref, y_total).item())
            VSTAT["checked_prefill"] += 1; VSTAT["equal_prefill"] += int(eq)
        return y_total

    def finish(self, x, y, scores):
        # must reproduce the original block's arithmetic exactly (lossless)
        if has_shared:  # Qwen3-Next / Qwen3.5 MoE
            y = (y * scores[..., None]).sum(axis=-2)
            return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        if gpt_oss:  # gpt_oss.MLPBlock: x * expand_dims(w, -1), then sum(-2)
            return (y * mx.expand_dims(scores, axis=-1)).sum(axis=-2)
        if bailing:  # aggregate_expert_outputs, then + shared_experts(x)
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
            return y + self.shared_experts(x) if self.shared_experts is not None else y
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)  # Qwen3-MoE

    def ref_call(self, x):
        """LES_REFERENCE: the stock mlx-lm block on the layer's complete original expert tensors, read from
        the checkpoint for this call only (no slot pool, no prediction). The reference for whole answers."""
        sw = experts_of(self); lid = self._lid
        saved = {proj: {c: getattr(getattr(sw, proj), c) for c in CN} for proj in PROJ}
        for proj in PROJ:
            for c in CN:
                setattr(getattr(sw, proj), c, read_orig(nat, lid, proj, c))
        out = orig_call(self, x)
        mx.eval(out)
        for proj in PROJ:
            for c, v in saved[proj].items():
                setattr(getattr(sw, proj), c, v)
        return out

    moe_cls.__call__ = ref_call if REFERENCE else moe_call


def greedy_dump(model, ids, max_tokens, eos):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model); steps = []
    def pick(lg):
        lg = lg.astype(mx.float32)
        top = mx.argsort(-lg)[:10]
        steps.append((np.array(top).tolist(), np.array(lg[top]).tolist()))
        return int(top[0].item())
    t0 = time.perf_counter()
    tok = pick(model(mx.array(ids)[None], cache=cache)[0, -1])
    t1 = time.perf_counter(); out = [tok]
    while len(out) < max_tokens and tok not in eos:
        tok = pick(model(mx.array([[tok]]), cache=cache)[0, -1]); out.append(tok)
    return out, t1 - t0, time.perf_counter() - t1, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("ref")
    ap.add_argument("max_tokens", nargs="?", type=int, default=128)
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--prompts", default="explain_en,code_py,chat_ru")
    ap.add_argument("--show", action="store_true", help="print generated text")
    ap.add_argument("--budget-gb", type=float, default=0, help="total RAM target; sets --slots automatically")
    a = ap.parse_args()
    from mlx_lm import load
    mx.set_cache_limit(64 * 2**20)
    model, tok = load(a.model_dir, lazy=True)
    L = len(get_layers(model)); E = get_layers(model)[0].mlp.num_experts
    if EMBED_SSD:
        print(f"[embed] token embedding on SSD: {offload_embedding(model, a.model_dir)}", flush=True)
    if a.budget_gb:
        nonexp, expert_bytes = 0, 0
        for path in sorted(glob.glob(os.path.join(a.model_dir, "*.safetensors"))):
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
            for name, v in hd.items():
                if name == "__metadata__" or "vision" in name or "visual" in name or "mtp." in name:
                    continue
                if EMBED_SSD and "embed_tokens" in name:
                    continue
                size = v["data_offsets"][1] - v["data_offsets"][0]
                if ".switch_mlp." in name:
                    if ".layers.0." in name:
                        expert_bytes += size // v["shape"][0]
                else:
                    nonexp += size
        overhead = OVERHEAD_GB * 1e9  # python, tokenizer, MLX/Metal buffers, KV (measured ~0.6 GB)
        a.slots = int((a.budget_gb * 1e9 - nonexp - overhead) // expert_bytes)
        print(f"[budget] {a.budget_gb} GB: non-expert weights {nonexp/1e9:.2f} GB, expert {expert_bytes/2**20:.2f} MiB "
              f"-> slots={a.slots} ({a.slots*expert_bytes/1e9:.2f} GB, {a.slots/(L*E)*100:.1f}% of all experts)", flush=True)
    nat = Native(a.model_dir, a.slots, L, E, a.prefetch, a.threads)
    install(model, nat)
    mx.eval(model.parameters())
    mx.reset_peak_memory()
    print(f"[native] slots={a.slots} ({a.slots*nat.slot_bytes/2**30:.2f} GiB), q={nat.q}, prefetch top-{a.prefetch}, "
          f"threads={a.threads}; MLX active {mx.get_active_memory()/2**30:.2f} GiB", flush=True)
    ref = json.load(open(a.ref)) if a.ref != "none" else {}
    report = {}; dumps = {}
    for name in a.prompts.split(","):
        ids = chat_ids(tok, PROMPTS[name])
        lib.les_reset_stats(nat.h)
        t_wall0 = time.time()
        out, tp, td, steps = greedy_dump(model, ids, a.max_tokens, set(tok.eos_token_ids))
        st = nat.stats()
        if DUMP:
            dumps[name] = {"tokens": out, "top10": steps}
        same = (out == ref[name]["tokens"]) if name in ref else None
        if a.show:
            print(f"--- {name} output ---\n{tok.decode(out)}\n---", flush=True)
        r = {"identical_to_resident": same, "tokens": len(out), "prefill_s": round(tp, 2),
             "decode_tok_s": round((len(out) - 1) / td, 2), "GB_read": round(st["bytes"] / 1e9, 1),
             "hit": st["hit"], "prefetch_hit": st["prefetch_hit"], "miss": st["miss"],
             "prefetch_wasted": st["prefetch_wasted"], "evict": st["evict"], "io_wait_s": round(st["wait_us"] / 1e6, 1),
             "decode_s": round(td, 2), "t_start": round(t_wall0, 2), "t_end": round(time.time(), 2), "prefetch_issued": st["prefetch_issued"],
             "GB_wasted_prefetch": round(st["prefetch_wasted"] * nat.slot_bytes / 1e9, 1),
             "GB_per_token": round(st["bytes"] / 1e9 / max(1, len(out)), 3),
             "GB_read_actual": round(st.get("read_bytes", -1) / 1e9, 1), "cancelled_jobs": st.get("cancelled_jobs", -1)}
        report[name] = r
        print(f"{name}: {json.dumps(r)}", flush=True)
    if PROF is not None:
        n = max(1, PROF["layers"] // L)
        print(f"[prof] per decode token: GPU wait {PROF['gpu_wait_ms']/n:.1f} ms, host in-layer (incl. I/O wait) "
              f"{PROF['in_layer_ms']/n:.1f} ms, host between layers {PROF['host_between_ms']/n:.1f} ms", flush=True)
    if TRACE is not None:
        import pickle
        pickle.dump(TRACE, open(os.environ["LES_TRACE"], "wb"))
        print(f"trace saved: {len(TRACE)} layer-steps -> {os.environ['LES_TRACE']}", flush=True)
    peak = mx.get_peak_memory() / 2**30
    fp = footprint_mb()
    print(f"MLX peak memory {peak:.2f} GiB; process RSS {rss_mb()/1024:.2f} GiB; {fp}", flush=True)
    if VERIFY_ORIG:
        print(f"[verify] layers {sorted(VERIFY_ORIG)}: {VSTAT['equal']}/{VSTAT['checked']} block outputs bit-identical "
              f"to original code+weights, max |diff| {VSTAT['max_abs']}", flush=True)
        report["_verify"] = dict(VSTAT)
    if DUMP:
        json.dump(dumps, open(DUMP, "w"))
    report["_memory"] = {"mlx_peak_GiB": round(peak, 2), "footprint": fp}
    os.makedirs("les_results", exist_ok=True)
    tag = os.environ.get("LES_NATIVE_LIB", "les_native.dylib").replace(".dylib", "")
    json.dump(report, open(f"les_results/v7_{os.path.basename(a.model_dir.rstrip('/'))}_{tag}_slots{a.slots}_pf{a.prefetch}.json", "w"), indent=1)


if __name__ == "__main__":
    main()


# ---- query-blocked exact causal attention for prefill (head_dim 256 has no fused MLX prefill kernel,
# so the unfused path materialises [heads, q, ctx] scores: ~1 GiB at 32k ctx with 512-token chunks).
ATTN_QBLOCK = int(os.environ.get("LES_ATTN_QBLOCK", "256"))  # verified bit-exact vs unblocked


def _install_blocked_attention():
    import mlx_lm.models.qwen3_next as qn
    orig = qn.scaled_dot_product_attention

    def blocked(queries, keys, values, cache, scale, mask, sinks=None):
        Lq, Lk = queries.shape[2], keys.shape[2]
        if (Lq <= ATTN_QBLOCK or sinks is not None or hasattr(cache, "bits")
                or not (mask is None or (isinstance(mask, str) and mask == "causal"))):
            return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        outs = []
        for s0 in range(0, Lq, ATTN_QBLOCK):
            e0 = min(Lq, s0 + ATTN_QBLOCK)
            kend = Lk - (Lq - e0) if mask == "causal" else Lk  # bottom-right aligned causal block
            o = mx.fast.scaled_dot_product_attention(queries[:, :, s0:e0], keys[:, :, :kend], values[:, :, :kend],
                                                     scale=scale, mask=mask)
            mx.eval(o); outs.append(o)
        return mx.concatenate(outs, axis=2)

    qn.scaled_dot_product_attention = blocked


if ATTN_QBLOCK:
    _install_blocked_attention()
