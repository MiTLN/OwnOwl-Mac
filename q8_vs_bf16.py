"""How much does the 8-bit (Q8) non-expert build change the model vs the original bf16 one?
Step 1 (bf16 model dir):  greedy-generate N tokens per prompt, save tokens and full log-probs of every step.
Step 2 (Q8 model dir):   (a) teacher-forced: feed the bf16 prompt+tokens, compare every step's distribution
                          (top-1 agreement, KL(bf16||Q8), max |dlogprob| on the bf16 top-1 token);
                          (b) free greedy generation: index of the first token that differs from bf16.
  python3 q8_vs_bf16.py dump  gpt_oss_120b_bf16 --pack pack_gpt_oss_120b --out review/q8bf16
  python3 q8_vs_bf16.py score gpt_oss_120b      --pack pack_gpt_oss_120b --out review/q8bf16"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["dump", "score"])
ap.add_argument("model_dir")
ap.add_argument("--pack", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--budget-gib", type=float, default=16)
a = ap.parse_args()
os.environ["LES_PACK"] = a.pack
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import les_core as C
from compare_engines_data import PROMPTS
from mlx_lm.models.cache import make_prompt_cache

os.makedirs(a.out, exist_ok=True)
eng = C.Engine(a.model_dir, budget_bytes=a.budget_gib * 2**30, max_ctx=4096)
print("[q8bf16] plan", json.dumps(eng.plan), flush=True)


def logprobs(lg):
    lg = lg.astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def greedy(ids):
    toks, lps = [], []
    eng.reset()
    for kind, v in eng.generate(ids, max_tokens=a.tokens, logits_hook=lambda lg: lps.append(np.array(logprobs(lg.reshape(-1)), dtype=np.float16))):
        if kind == "token":
            toks.append(int(v))
    return toks, lps


def teacher_forced(ids, toks):
    """log-probs predicting toks[i] given ids + toks[:i], computed in prefill-sized chunks"""
    eng.reset()
    cache = make_prompt_cache(eng.model)
    seq = list(ids) + list(toks[:-1])
    out, step = [], 256
    for s in range(0, len(seq), step):
        lg = eng.model(mx.array([seq[s:s + step]]), cache=cache)[0]
        mx.eval(lg)
        for j in range(lg.shape[0]):
            if s + j >= len(ids) - 1:
                out.append(np.array(logprobs(lg[j]), dtype=np.float32))
    return out[:len(toks)]


ids_path = os.path.join(a.out, "ids.json")
if a.mode == "dump":
    allids = {n: eng.chat_ids([{"role": "user", "content": p}]) for n, p in PROMPTS.items()}  # frozen inputs
    json.dump({n: list(map(int, v)) for n, v in allids.items()}, open(ids_path, "w"))
    for n, ids in allids.items():
        toks, lps = greedy(ids)
        tf = np.stack(teacher_forced(ids, toks))  # reference = bf16 teacher-forced (same arithmetic path as step 2)
        np.save(os.path.join(a.out, f"bf16_{n}.npy"), tf.astype(np.float16))
        json.dump(toks, open(os.path.join(a.out, f"bf16_{n}.tokens.json"), "w"))
        g = np.stack(lps).astype(np.float32); k = min(len(g), len(tf))
        floor = {"top1_agree_pct": round(100 * float((g[:k].argmax(-1) == tf[:k].argmax(-1)).mean()), 2),
                 "kl_mean": float((np.exp(g[:k]) * (g[:k] - tf[:k])).sum(-1).mean())}
        json.dump(floor, open(os.path.join(a.out, f"bf16_{n}.noise_floor.json"), "w"))
        print(f"[q8bf16] dumped {n}: {len(toks)} tokens; noise floor bf16 decode vs bf16 teacher-forced {floor}", flush=True)
else:
    allids = json.load(open(ids_path))
    res = {}
    for n, ids in allids.items():
        ref = np.load(os.path.join(a.out, f"bf16_{n}.npy")).astype(np.float32)
        rtok = json.load(open(os.path.join(a.out, f"bf16_{n}.tokens.json")))
        tf = np.stack(teacher_forced(ids, rtok))
        k = min(len(ref), len(tf))
        p = np.exp(ref[:k])
        kl = (p * (ref[:k] - tf[:k])).sum(-1)
        top1 = (ref[:k].argmax(-1) == tf[:k].argmax(-1))
        d_ref_tok = np.abs(ref[np.arange(k), rtok[:k]] - tf[np.arange(k), rtok[:k]])
        qtok, _ = greedy(ids)
        first = next((i for i, (x, y) in enumerate(zip(rtok, qtok)) if x != y), None)
        res[n] = {"steps": int(k), "top1_agree_pct": round(100 * float(top1.mean()), 2),
                  "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)), "kl_max": float(kl.max()),
                  "dlogprob_chosen_mean": float(d_ref_tok.mean()), "dlogprob_chosen_max": float(d_ref_tok.max()),
                  "free_greedy_first_diff_token": first, "free_greedy_identical": first is None and len(qtok) == len(rtok)}
        print(f"[q8bf16] {n}: {json.dumps(res[n])}", flush=True)
    allk = sum(r["steps"] for r in res.values())
    summ = {"prompts": len(res), "steps": allk,
            "top1_agree_pct": round(sum(r["top1_agree_pct"] * r["steps"] for r in res.values()) / allk, 2),
            "kl_mean": sum(r["kl_mean"] * r["steps"] for r in res.values()) / allk,
            "free_greedy_identical": sum(r["free_greedy_identical"] for r in res.values()),
            "first_diff_tokens": [r["free_greedy_first_diff_token"] for r in res.values()]}
    print("[q8bf16] SUMMARY " + json.dumps(summ), flush=True)
    json.dump({"summary": summ, "per_prompt": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
_E = sys.modules.get("les_engine7")
if _E is not None and getattr(_E, "VERIFY_ORIG", None):
    print("[q8bf16] MoE blocks vs stock mlx-lm:", json.dumps(dict(_E.VSTAT)), flush=True)
print("[q8bf16] plan:", json.dumps(eng.plan), flush=True)
