"""More policies on the 122B trace: per-layer LRFU (recency+frequency), adaptive per-layer quotas,
and the I/O effect of verifying k tokens per pass (speculative-style batching, 100% acceptance = upper bound)."""
import collections, pickle, sys, math
tr = pickle.load(open(sys.argv[1], "rb")); EMB = 5.06
L = max(t[0] for t in tr) + 1
steps = [(l, sorted(set(int(e) for e in inds)), list(map(float, sc))) for l, inds, sc, _ in tr]
ntok = len(steps) / L
nreq = sum(len(ex) for _, ex, _ in steps)
def rep(name, m, C):
    g = m * EMB / 1024 / ntok
    print(f"  C={C:5d} {name:40s} hit {100*(1-m/nreq):5.1f}%  {g:5.2f} GB/tok -> {5.9/g:5.1f} tok/s")

def per_layer_lrfu(C, lam):
    q = C // L; score = collections.defaultdict(float); cache = collections.defaultdict(set); m = 0
    for l, ex, sc in steps:
        m += sum(1 for e in ex if e not in cache[l])
        for e in list(score.keys()):
            if e[0] == l: score[e] *= lam
        for e, s in zip(ex, sc): score[(l, e)] += 1.0
        cand = set(cache[l]) | set(ex)
        cache[l] = set(sorted(cand, key=lambda e: -score[(l, e)])[:q])
    return m

def global_lrfu(C, lam_per_token):
    # one shared pool; score decays per token; evict lowest score
    score = {}; last = {}; cache = set(); m = 0; t = 0
    for i, (l, ex, sc) in enumerate(steps):
        t = i / L
        for e in ex:
            k = (l, e)
            s = score.get(k, 0.0) * (lam_per_token ** (t - last.get(k, t))); score[k] = s + 1; last[k] = t
            if k in cache: continue
            m += 1; cache.add(k)
        if len(cache) > C:
            cur = lambda k: score[k] * (lam_per_token ** (t - last[k]))
            for k in sorted(cache, key=cur)[: len(cache) - C]:
                cache.discard(k)
    return m

def batch_union(C, k):
    # per-layer recent cache; every k tokens one verify pass reads the union of uncached experts
    q = C // L; cache = collections.defaultdict(list); m = 0
    by_tok = collections.defaultdict(list)
    for i, (l, ex, sc) in enumerate(steps):
        by_tok[i // L].append((l, ex))
    toks = sorted(by_tok)
    for b in range(0, len(toks), k):
        blk = toks[b:b + k]
        per_layer = collections.defaultdict(list)
        for t in blk:
            for l, ex in by_tok[t]: per_layer[l].append(ex)
        for l, lists in per_layer.items():
            need = set().union(*map(set, lists))
            m += len(need - set(cache[l]))
            order = []
            for ex in reversed(lists):
                for e in ex:
                    if e not in order: order.append(e)
            for e in cache[l]:
                if e not in order: order.append(e)
            cache[l] = order[:q]
    return m

for C in map(int, sys.argv[2:]):
    print(f"== C={C} ({C*EMB/1024:.2f} GB) ==")
    for lam in (0.5, 0.8, 0.95):
        rep(f"per-layer LRFU lambda={lam}", per_layer_lrfu(C, lam), C)
    for lam in (0.7, 0.9):
        rep(f"global LRFU lambda/token={lam}", global_lrfu(C, lam), C)
    for k in (1, 2, 4, 8):
        rep(f"verify {k} tok/pass (100% accepted)", batch_union(C, k), C)
