"""MoE lab: measures two lossless ideas on the real Qwen3-30B-A3B (resident in RAM, MLX).

A) Cache-only self-draft: the SAME model drafts tokens using only the experts that are
   already in a RAM cache (no SSD reads for drafting, no extra draft model). The full model
   then verifies k drafted tokens in ONE pass (reads the union of their experts once).
   Output is identical to normal greedy decoding (standard speculative verification).
   We measure: acceptance (tokens per verify pass) and SSD bytes per produced token.

B) Next-layer expert prediction: apply layer L+1's router to layer L's hidden state to
   prefetch L+1's experts while L computes. Wrong guesses only cost an extra read.

Method (teacher forcing, fast): reference greedy text is generated once; then full-sequence
forward passes record routing; drafts are evaluated per position with per-token expert masks.
Usage: python3 moe_lab.py [max_tokens]
"""
import json, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.models import qwen3_moe as Q

MAXTOK = int(sys.argv[1]) if len(sys.argv) > 1 else 160
EXPERT_BYTES = 2654208
SSD_GBPS = 6.5
PROMPTS = {
    "explain_en": "Explain, in practical terms, how to design a memory hierarchy for serving Mixture-of-Experts language models, including DRAM, NAND SSD, prefetching and energy.",
    "code_py": "Write a Python function that parses a CSV file of transactions (date, amount, category), and returns monthly totals per category. Include type hints and a short docstring.",
    "chat_ru": "Расскажи простыми словами, почему небо голубое, и приведи пару интересных фактов о свете.",
}

model, tok = load("mlx-community/Qwen3-30B-A3B-4bit")
layers = model.model.layers
NL = len(layers)
E = layers[0].mlp.num_experts
K = layers[0].mlp.top_k

STATE = {"mask": None, "record": None}

def moe_call(self, x):
    gates = mx.softmax(self.gate(x), axis=-1, precise=True)
    if STATE["mask"] is not None:
        gates = mx.where(STATE["mask"][self._lid], gates, 0.0)
    inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:
        scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-9)
    if STATE["record"] is not None:
        STATE["record"]["inds"][self._lid] = inds
    y = self.switch_mlp(x, inds)
    return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)

def layer_call(self, x, mask=None, cache=None):
    r = self.self_attn(self.input_layernorm(x), mask, cache)
    h = x + r
    out = h + self.mlp(self.post_attention_layernorm(h))
    rec = STATE["record"]
    if rec is not None:
        rec["h"][self._lid] = h
        rec["out"][self._lid] = out
    return out

Q.Qwen3MoeSparseMoeBlock.__call__ = moe_call
Q.Qwen3MoeDecoderLayer.__call__ = layer_call
for i, l in enumerate(layers):
    l._lid = i
    l.mlp._lid = i

def forward(ids, mask=None, record=False):
    STATE["mask"] = mask
    STATE["record"] = {"inds": {}, "h": {}, "out": {}} if record else None
    logits = model(mx.array(ids)[None])
    mx.eval(logits)
    rec = STATE["record"]
    STATE["mask"] = None; STATE["record"] = None
    return logits[0], rec

results = {}
for name, prompt in PROMPTS.items():
    print(f"\n===== {name} =====", flush=True)
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    t = time.perf_counter()
    text = generate(model, tok, chat, max_tokens=MAXTOK, verbose=False)
    print(f"reference: {MAXTOK} tok in {time.perf_counter()-t:.1f}s", flush=True)
    P = tok.encode(chat, add_special_tokens=False)
    O = tok.encode(text, add_special_tokens=False)[:MAXTOK]
    ids = P + O
    T, np0 = len(ids), len(P)
    logits, rec = forward(ids, record=True)
    pred = np.array(mx.argmax(logits, axis=-1))
    full_match = float(np.mean(pred[np0 - 1:T - 1] == np.array(O)))
    print(f"sanity: full-model teacher-forced argmax == reference: {full_match:.3f}", flush=True)
    R = np.stack([np.array(rec["inds"][l][0]) for l in range(NL)])  # [NL, T, K]

    # ---------- B) next-layer prediction ----------
    predres = {}
    for tag, src, ahead in (("early_h_L", "h", 1), ("late_out_L", "out", 1), ("early_h_L_2ahead", "h", 2)):
        rec_hits = {8: [], 12: [], 16: []}
        for l in range(NL - ahead):
            tgt = layers[l + ahead]
            x = tgt.post_attention_layernorm(rec[src][l])
            g = tgt.mlp.gate(x)[0]
            order = np.array(mx.argsort(-g, axis=-1))[np0:]  # decode positions only
            true = R[l + ahead, np0:]
            for n in rec_hits:
                top = order[:, :n]
                rec_hits[n].append(np.mean([len(set(top[i]) & set(true[i])) / K for i in range(len(true))]))
        predres[tag] = {f"recall@{n}": round(float(np.mean(v)), 4) for n, v in rec_hits.items()}
        print(f"B prediction {tag}: {predres[tag]}", flush=True)

    # ---------- A) cache-only self-draft ----------
    sets = [[set(R[l, t]) for t in range(T)] for l in range(NL)]
    def allowed_recent(w):
        M = np.zeros((NL, T, E), dtype=bool); sizes = []
        for l in range(NL):
            for t in range(T):
                s = set().union(*sets[l][max(0, t - w):t]) if t > 0 else set()
                M[l, t, list(s)] = True
                if t >= np0: sizes.append(len(s))
        return M, float(np.mean(sizes))
    def allowed_hot(S, M=None):
        M = np.zeros((NL, T, E), dtype=bool) if M is None else M.copy()
        for l in range(NL):
            cnt = np.bincount(R[l, :np0].ravel(), minlength=E)  # known after prefill
            M[l, :, np.argsort(-cnt)[:S]] = True
        return M
    policies = {}
    for w in (1, 2, 4, 8):
        policies[f"recent{w}"] = allowed_recent(w)
    m4, s4 = policies["recent4"]
    policies["recent4+hot16"] = (allowed_hot(16, m4), None)
    policies["hot32"] = (allowed_hot(32), 32.0)
    pres = {}
    for pname, (M, size) in policies.items():
        if size is None:
            size = float(M[:, np0:, :].sum(-1).mean())
        lg, _ = forward(ids, mask=mx.array(M))  # mask[layer] has shape [T, E]
        dp = np.array(mx.argmax(lg, axis=-1))
        match = (dp[np0 - 1:T - 1] == np.array(O))  # draft predicts next token correctly given true prefix
        out = {"cache_experts_per_layer": round(size, 1),
               "cache_GB": round(size * NL * EXPERT_BYTES / 1e9, 2),
               "draft_token_match": round(float(match.mean()), 3)}
        for k in (0, 2, 4, 8):
            i = 0; passes = 0; miss_bytes = 0
            while i < len(O):
                m = 0
                if k:
                    while m < k and i + m < len(O) and match[i + m]: m += 1
                step = min(m + 1, len(O) - i)
                # verify pass covers tokens i..i+k (k drafted + 1 bonus); cache = allowed set at position i
                span = range(np0 + i, min(np0 + i + (k + 1 if k else 1), T))
                for l in range(NL):
                    need = set().union(*[sets[l][t] for t in span])
                    cached = set(np.nonzero(M[l, np0 + i])[0])
                    miss_bytes += len(need - cached) * EXPERT_BYTES
                passes += 1; i += step
            bpt = miss_bytes / len(O)
            out[f"k{k}"] = {"tok_per_pass": round(len(O) / passes, 2), "GB_per_token": round(bpt / 1e9, 3),
                            "io_bound_tok_s": round(SSD_GBPS * 1e9 / bpt, 1) if bpt else None}
        pres[pname] = out
        print(f"A {pname}: {json.dumps(out)}", flush=True)
    results[name] = {"sanity_match": full_match, "prediction": predres, "self_draft": pres}

json.dump(results, open("moe_lab_results.json", "w"), indent=1, ensure_ascii=False)
print("\nSaved moe_lab_results.json")
