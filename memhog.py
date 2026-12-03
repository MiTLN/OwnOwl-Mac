"""Simulated user workload for the memory-pressure test: allocates N GiB of anonymous memory and keeps
touching all of it (one write per 16 KiB page every few seconds), like busy apps that stay in use.
  python3 memhog.py <GiB> [--period 5]       (runs until killed; prints how long each touch pass took)"""
import argparse, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("gib", type=float)
ap.add_argument("--period", type=float, default=5.0)
a = ap.parse_args()
n = int(a.gib * 2**30)
buf = np.ones(n, dtype=np.uint8)  # really allocated and written
step = 16384
print(f"[memhog] holding {a.gib} GiB", flush=True)
k = 0
while True:
    t = time.time()
    buf[::step] += 1  # touch every page: keeps it in the working set (swapped pages come back -> visible cost)
    dt = time.time() - t
    k += 1
    print(f"[memhog] {time.time():.1f} touch pass {dt * 1000:.0f} ms", flush=True)  # app responsiveness
    time.sleep(max(0.0, a.period - dt))
