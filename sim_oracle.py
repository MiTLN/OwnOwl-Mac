"""Predictor headroom on the decode trace: current lookahead predictor vs an oracle that knows the
next layer's real experts (and mixtures), under the current cache policy (decay 0.9 + keep unused)."""
import sys, random
sys.argv = [sys.argv[0], "trace_122b.pkl"] + sys.argv[1:]
exec(open("sim_policy.py").read().split("for P in map")[0])
real = steps
oracle = []
for i, (l, ranked, pred) in enumerate(real):
    nxt = real[i + 1][1] if i + 1 < len(real) and real[i + 1][0] == l + 1 else []
    oracle.append((l, ranked, nxt))
acc_hit = acc_all = 0
for (l, r, p), (_, _, o) in zip(real, oracle):
    if o:
        acc_all += len(o); acc_hit += len(set(p) & set(o))
print(f"current predictor recall of next-layer experts: {100*acc_hit/acc_all:.1f}%")
P = 2456
def go(name, st, **kw):
    global steps
    steps = st
    r, m, w, h = run(P, freq=0.9, keep_wasted="mid", **kw)
    io_ms = r * MB / 6.2  # ms per token if the SSD ran at 6.2 GB/s the whole time
    print(f"  {name:38s} reads {r:6.1f} ({r*MB/1000:.3f} GB/tok)  demand misses {m:5.1f}  unused {w:5.1f}  SSD floor {io_ms:5.0f} ms/tok -> <= {1000/io_ms:4.1f} tok/s")
go("current predictor (top-8)", real)
go("oracle (exact next-layer experts)", oracle)
random.seed(0)
for frac in (0.5, 0.75):
    mix = []
    for (l, r, p), (_, _, o) in zip(real, oracle):
        good = [e for e in p if e in o]; bad = [e for e in p if e not in o]; miss = [e for e in o if e not in p]
        fix = round(frac * min(len(bad), len(miss)))
        mix.append((l, r, good + miss[:fix] + bad[fix:]))
    go(f"{int(frac*100)}% of current errors fixed", mix)
go("current predictor + oracle union", [(l, r, list(dict.fromkeys(list(o) + list(p)))) for (l, r, p), (_, _, o) in zip(real, oracle)], pf_n=16)
