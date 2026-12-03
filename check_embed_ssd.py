"""After moving the bf16 embedding to SSD: greedy tokens of gpt_oss_120b_bf16 must equal the reference dumped
earlier with the in-RAM embedding (review/q8bf16/bf16_*.tokens.json, same frozen input ids)."""
import json, os, sys
os.environ.setdefault("LES_PACK", "pack_gpt_oss_120b")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import les_core as C

D = "review/q8bf16"
eng = C.Engine("gpt_oss_120b_bf16", budget_bytes=16 * 2**30, max_ctx=4096)
print("[embed] plan", json.dumps(eng.plan), flush=True)
ids = json.load(open(f"{D}/ids.json"))
ok = 0
for n, x in ids.items():
    ref = json.load(open(f"{D}/bf16_{n}.tokens.json"))
    eng.reset()
    toks = [int(v) for k, v in eng.generate(x, max_tokens=len(ref)) if k == "token"]
    same = toks == ref; ok += same
    print(f"[embed] {n}: {'identical' if same else 'DIFFERENT'} ({len(toks)} tokens)", flush=True)
print(f"[embed] SUMMARY {ok}/{len(ids)} identical, embed_on_ssd={eng.plan['embed_on_ssd']}, slots={eng.plan['slots']}")
