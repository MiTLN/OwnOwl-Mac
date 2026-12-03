"""Which sub-module of a decoder layer creates the transient memory during a prefill chunk?
Wraps every layer's attention / linear-attention / MLP call and records MLX peak above active-before.
Usage: LES_PREFILL_STEP=512 python3 probe_prefill_mem.py <model_dir> <pack> <slots> <chunk_tokens>"""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import les_core as C
import les_engine7 as E

model_dir, pack, slots, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
eng = C.Engine(model_dir, slots=slots, max_ctx=n + 64, pack=pack)
layers = E.get_layers(eng.model)
peak = collections.defaultdict(float)


def wrap(obj, attr, tag):
    mod = getattr(obj, attr)
    cls = type(mod)
    orig = cls.__call__
    if getattr(orig, "_wrapped", False):
        return

    def call(self, *a, **k):
        mx.eval(a[0]); base = mx.get_active_memory(); mx.reset_peak_memory()
        out = orig(self, *a, **k)
        mx.eval(out)
        peak[type(self).__name__] = max(peak[type(self).__name__], (mx.get_peak_memory() - base) / 2**30)
        return out
    call._wrapped = True
    cls.__call__ = call


for l in layers:
    for attr in ("self_attn", "linear_attn", "mlp"):
        if hasattr(l, attr):
            wrap(l, attr, attr)
# whole-layer view as well
lcls = type(layers[0]); lorig = lcls.__call__
def lcall(self, *a, **k):
    mx.eval(a[0]); base = mx.get_active_memory(); mx.reset_peak_memory()
    out = lorig(self, *a, **k); mx.eval(out)
    peak["DecoderLayer(total)"] = max(peak["DecoderLayer(total)"], (mx.get_peak_memory() - base) / 2**30)
    return out
lcls.__call__ = lcall

ids = eng.tok.encode("word " * n)[:n]
from mlx_lm.models.cache import make_prompt_cache
cache = make_prompt_cache(eng.model)
base = mx.get_active_memory(); mx.reset_peak_memory()
h = eng.model(mx.array(ids)[None], cache=cache)
mx.eval([c.state for c in cache])
print(f"[mem] chunk {n} tokens: whole forward (without lm_head eval) peak +{(mx.get_peak_memory()-base)/2**30:.3f} GiB")
for k, v in sorted(peak.items(), key=lambda x: -x[1]):
    print(f"[mem]   {k:28s} transient peak {v:.3f} GiB")
