"""I/O ceiling for the real expert access pattern, no compute.
Replays per-layer expert requests from a trace against the cold model copy (F_NOCACHE),
with pipeline depth D (layers in flight). Tells whether the engine or the SSD is the limit.
Usage: python3 io_replay.py <cold_model_dir> <trace.jsonl> [max_events]"""
import concurrent.futures as cf, fcntl, glob, json, os, struct, sys, time
import numpy as np

D, TR = sys.argv[1], sys.argv[2]
MAXEV = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
idx = {}
for path in sorted(glob.glob(os.path.join(D, "*.safetensors"))):
    fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
    for name, v in hd.items():
        if ".switch_mlp." in name:
            l = int(name.split("layers.")[1].split(".")[0])
            o0, o1 = v["data_offsets"]
            idx.setdefault(l, []).append((fd, 8 + n + o0, (o1 - o0) // v["shape"][0]))
ev = [json.loads(x) for x in open(TR)]
ev = [e for e in ev if len(e["experts"]) == 8][:MAXEV]
bufs = [bytearray(800 * 1024) for _ in range(256)]

def read_expert(l, e, k):
    b = memoryview(bufs[k % 256])
    for fd, base, per in idx[l]:
        os.preadv(fd, [b[:per]], base + e * per)
    return sum(p for _, _, p in idx[l])

for depth in (1, 2, 3):
    for threads in (16, 64):
        pool = cf.ThreadPoolExecutor(threads)
        t = time.perf_counter(); total = 0; inflight = []; k = 0
        for e in ev:
            l = int(e["layer"].split("layers.")[1].split(".")[0])
            futs = []
            for x in e["experts"]:
                futs.append(pool.submit(read_expert, l, x, k)); k += 1
            inflight.append(futs)
            if len(inflight) >= depth:
                for f in inflight.pop(0):
                    total += f.result()
        for futs in inflight:
            for f in futs:
                total += f.result()
        dt = time.perf_counter() - t
        print(f"depth={depth} threads={threads}: {total/dt/1e9:.2f} GB/s, {len(ev)/dt:.0f} layers/s "
              f"-> {len(ev)/dt/48:.1f} tok/s if every expert missed", flush=True)
        pool.shutdown()
