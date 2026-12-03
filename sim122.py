"""Offline cache-policy simulator on a real decode routing trace (LES_TRACE pickle).
Counts expert reads per token (demand misses) for a cache of C experts, under several policies,
plus Belady's optimal (knows the future) as the upper bound for ANY lossless cache policy.
Usage: python3 sim122.py trace.pkl expert_MB C1 [C2 ...]"""
import collections, pickle, sys, heapq
import numpy as np

tr = pickle.load(open(sys.argv[1], "rb"))
EMB = float(sys.argv[2])
caps = [int(c) for c in sys.argv[3:]]
L = max(t[0] for t in tr) + 1
steps = [(l, sorted(set(int(e) for e in inds)), sc, pred) for l, inds, sc, pred in tr]
seq = [(l, e) for l, ex, _, _ in steps for e in ex]
ntok = len(steps) / L
print(f"trace: {len(steps)} layer-steps = {ntok:.0f} tokens, {len(seq)} expert requests, "
      f"{len(set(seq))} distinct experts used")

# routing concentration: share of requests covered by the top-x% most used experts
cnt = collections.Counter(seq)
tot = sum(cnt.values()); acc = 0
for i, (k, v) in enumerate(cnt.most_common(), 1):
    acc += v
    for frac in (0.05, 0.10, 0.20):
        if i == int(frac * L * 256):
            print(f"  top {frac*100:.0f}% of experts serve {acc/tot*100:.1f}% of requests")


def report(name, misses, C):
    gbt = misses * EMB / 1024 / ntok
    print(f"  C={C:5d} {name:28s} hit {100*(1-misses/len(seq)):5.1f}%  {gbt:5.2f} GB/token  "
          f"-> I/O bound {5.9/gbt:5.1f} tok/s")


def lru(C):
    c = collections.OrderedDict(); m = 0
    for k in seq:
        if k in c: c.move_to_end(k)
        else:
            m += 1; c[k] = 1
            if len(c) > C: c.popitem(last=False)
    return m


def per_layer_recent(C):  # current LES policy: quota per layer, most recent tokens first
    q = max(1, C // L); cache = collections.defaultdict(list); m = 0
    for l, ex, sc, _ in steps:
        have = set(cache[l]); m += sum(1 for e in ex if e not in have)
        order = [e for e in ex] + [e for e in cache[l] if e not in ex]
        cache[l] = order[:q]
    return m


def lfu_decay(C, decay=0.9):  # global, score = exponentially decayed frequency
    score = collections.defaultdict(float); cache = set(); m = 0; t = 0
    last = {}
    for k in seq:
        t += 1
        s = score[k] * (decay ** ((t - last.get(k, t)) / 384)); score[k] = s + 1; last[k] = t
        if k in cache: continue
        m += 1
        if len(cache) >= C:
            def cur(x): return score[x] * (decay ** ((t - last[x]) / 384))
            v = min(cache, key=cur)
            if cur(v) < score[k]: cache.remove(v); cache.add(k)
        else:
            cache.add(k)
    return m


def belady(C):
    nxt = [0] * len(seq); pos = {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = pos.get(seq[i], 1 << 60); pos[seq[i]] = i
    cache = {}; heap = []; m = 0
    for i, k in enumerate(seq):
        if k in cache:
            cache[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k)); continue
        m += 1
        if len(cache) >= C:
            while True:
                nn, v = heapq.heappop(heap)
                if v in cache and cache[v] == -nn:
                    del cache[v]; break
        cache[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k))
    return m


def static_hot(C):
    hot = set(k for k, _ in cnt.most_common(C))
    return sum(1 for k in seq if k not in hot)


for C in caps:
    print(f"\n== cache capacity {C} experts ({C*EMB/1024:.2f} GB) ==")
    report("LRU (global)", lru(C), C)
    report("per-layer recent (LES now)", per_layer_recent(C), C)
    report("decayed-LFU (global)", lfu_decay(C), C)
    report("static hottest (oracle freq)", static_hot(C), C)
    report("BELADY optimal (upper bound)", belady(C), C)

# prefetch precision of the lookahead router on this model
tp = fp = fn = 0
for i in range(len(steps) - 1):
    l, ex, sc, pred = steps[i]
    l2, ex2, _, _ = steps[i + 1]
    if pred is None or l2 != l + 1: continue
    p = set(int(x) for x in np.ravel(pred)); t = set(ex2)
    tp += len(p & t); fp += len(p - t); fn += len(t - p)
if tp:
    print(f"\nlookahead top-8: recall {tp/(tp+fn)*100:.1f}%, precision {tp/(tp+fp)*100:.1f}%")
