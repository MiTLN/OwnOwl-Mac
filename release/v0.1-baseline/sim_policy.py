"""Replay the decode routing trace (with the lookahead predictions) through models of the native
scheduler, to compare cache / prefetch policies by SSD reads per token and demand misses per token.
Usage: python3 sim_policy.py trace_122b.pkl P [P ...]"""
import collections, pickle, sys

tr = pickle.load(open(sys.argv[1], "rb"))
L = max(int(t[0]) for t in tr) + 1
steps = []
for l, inds, sc, pred in tr:
    acc = collections.OrderedDict()
    for e, s in zip(inds.tolist(), sc.tolist()):
        acc[e] = acc.get(e, 0.0) + s
    ranked = [e for e, _ in sorted(acc.items(), key=lambda x: -x[1])]
    steps.append((int(l), ranked, [] if pred is None else [int(p) for p in pred]))
NT = len(steps) / L
MB = 5.306  # MB per expert


def run(P, keep_wasted=None, global_lru=False, pf_n=8, freq=0.0):
    q = (P - 24) // L
    cache = [[] for _ in range(L)]          # per layer, priority order
    res = [set() for _ in range(L)]          # resident (cache + pending + in-use)
    pend = [set() for _ in range(L)]
    deferred = 0
    used = sum(len(c) for c in cache)
    free = P
    reads = misses = wasted = pfh = hits = 0
    cnt = collections.Counter()
    last = {}
    t = 0
    for i, (l, ranked, pred) in enumerate(steps):
        t = i / L
        free += deferred; deferred = 0
        # prefetch next layer
        if l + 1 < L:
            for e in pred[:pf_n]:
                if e in res[l + 1]:
                    continue
                if free <= 4:
                    continue
                free -= 1; res[l + 1].add(e); pend[l + 1].add(e); reads += 1
        # ensure
        for e in ranked:
            cnt[(l, e)] += 1; last[(l, e)] = t
            if e in res[l]:
                if e in pend[l]:
                    pend[l].discard(e); pfh += 1
                else:
                    hits += 1
                continue
            misses += 1; reads += 1
            if free == 0:  # evict from other layers' cache tails, going backwards
                for back in range(1, L):
                    ll = (l - back) % L
                    if global_lru:
                        break
                    if cache[ll]:
                        x = cache[ll].pop(); res[ll].discard(x); free += 1
                        break
                if global_lru and free == 0:
                    best = None
                    for ll in range(L):
                        if ll == l or not cache[ll]:
                            continue
                        x = cache[ll][-1]
                        if best is None or last.get((ll, x), -1) < last.get(best, -1):
                            best = (ll, x)
                    cache[best[0]].remove(best[1]); res[best[0]].discard(best[1]); free += 1
            free -= 1; res[l].add(e)
        # unused prefetches of this layer
        unused = [e for e in pend[l]]
        wasted += len(unused)
        pend[l].clear()
        if not keep_wasted:
            for e in unused:
                res[l].discard(e); free += 1
            unused = []
        # retain
        old = [e for e in cache[l] if e in res[l] and e not in ranked]
        if freq:  # old entries ordered by decayed frequency instead of recency
            old.sort(key=lambda e: -(cnt[(l, e)] * (freq ** (t - last.get((l, e), t)))))
        if keep_wasted == "mid":
            order = ranked + [e for e in unused if e not in ranked] + [e for e in old if e not in unused]
        elif keep_wasted == "end":
            order = ranked + [e for e in old if e not in unused] + [e for e in unused if e not in ranked]
        else:
            order = ranked + old
        qq = q if not global_lru else 10**9
        cache[l] = order[:qq]
        for e in order[qq:]:
            res[l].discard(e); deferred += 1
        if global_lru:  # keep global occupancy <= P - 24
            tot = sum(len(c) for c in cache)
            while tot > P - 24:
                best = None
                for ll in range(L):
                    if not cache[ll]:
                        continue
                    x = cache[ll][-1]
                    if best is None or last.get((ll, x), -1) < last.get(best, -1):
                        best = (ll, x)
                cache[best[0]].remove(best[1]); res[best[0]].discard(best[1]); deferred += 1; tot -= 1
    return reads / NT, misses / NT, wasted / NT, hits / NT


def belady(P):
    nxt = collections.defaultdict(list)
    seq = [(l, e) for l, r, _ in steps for e in r]
    for i, k in enumerate(seq):
        nxt[k].append(i)
    ptr = collections.Counter(); cache = set(); m = 0
    import heapq
    for i, k in enumerate(seq):
        ptr[k] += 1
        if k in cache:
            continue
        m += 1
        if len(cache) >= P:
            far = max(cache, key=lambda x: nxt[x][ptr[x]] if ptr[x] < len(nxt[x]) else 10**12)
            cache.discard(far)
        cache.add(k)
    return m / NT


for P in map(int, sys.argv[2:]):
    print(f"== P={P} slots, {NT:.0f} tokens; reads/token (GB), demand misses/token, unused prefetch/token, hits")
    for name, kw in [("current", {}), ("keep unused prefetch, end", {"keep_wasted": "end"}),
                     ("keep unused prefetch, mid", {"keep_wasted": "mid"}),
                     ("freq-ordered retention 0.9", {"freq": 0.9}), ("freq-ordered 0.98", {"freq": 0.98}),
                     ("global LRU (no per-layer quota)", {"global_lru": True}),
                     ("prefetch top-6", {"pf_n": 6}), ("prefetch top-4", {"pf_n": 4})]:
        r, m, w, h = run(P, **kw)
        print(f"  {name:34s} reads {r:6.1f} ({r*MB/1000:.3f} GB)  miss {m:5.1f}  unused {w:5.1f}  hits {h:5.1f}")
    if "--belady" in sys.argv[0:0] or True:
        pass
