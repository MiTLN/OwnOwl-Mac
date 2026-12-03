import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
from mlx_lm import load
import les_engine6 as E
d = os.path.expanduser("~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b")
model, tok = load(d, lazy=True)
inner = model.model if hasattr(model, "model") and hasattr(model.model, "embed_tokens") else model.language_model.model
emb = inner.embed_tokens
print("type", type(emb).__name__, "keys", list(emb.keys()) if hasattr(emb, "keys") else None)
print("has scales attr:", hasattr(emb, "scales"), "group", getattr(emb, "group_size", None), "bits", getattr(emb, "bits", None))
for a in ("args",):
    print("model.args tie:", getattr(getattr(model, a, None), "tie_word_embeddings", "n/a"))
print("lm.args tie:", getattr(getattr(model.language_model, "args", None), "tie_word_embeddings", "n/a"))
ref = emb(mx.array([[1, 500, 248000]]))
ok = E.offload_embedding(model, d)
print("offload ->", ok)
if ok:
    new = inner.embed_tokens(mx.array([[1, 500, 248000]]))
    print("bit-identical rows:", bool(mx.array_equal(ref, new).item()), new.shape, ref.dtype, new.dtype)
