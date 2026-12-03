"""Can C/ctypes write straight into a bfloat16 MLX array (no uint16 pool + per-call view)?
And how much does the per-call .view(bfloat16) of a big uint16 pool cost?"""
import ctypes, time
import numpy as np
import mlx.core as mx

a = mx.zeros((4,), dtype=mx.bfloat16); mx.eval(a)
mv = memoryview(a)
buf = (ctypes.c_char * mv.nbytes).from_buffer(mv)
one = np.array([1.0, 2.0, -3.0, 0.5], dtype=np.float32).view(np.uint32) >> 16  # float32 -> bf16 bits
ctypes.memmove(ctypes.addressof(buf), one.astype(np.uint16).tobytes(), 8)
print("bf16 write via ctypes ->", a.tolist(), "(expect [1,2,-3,0.5])")
b = a * 2; mx.eval(b); print("GPU sees it:", b.tolist())

# cost of per-call view on a large pool
pool = mx.zeros((822, 3072, 16), dtype=mx.uint16); mx.eval(pool)
w = mx.zeros((1, 3072), dtype=mx.bfloat16); mx.eval(w)
t = time.perf_counter()
for _ in range(48):
    v = pool.view(mx.bfloat16)
    y = (v[3] * 1).sum(); mx.eval(y)
dt = (time.perf_counter() - t) * 1e3
pb = mx.zeros((822, 3072, 16), dtype=mx.bfloat16); mx.eval(pb)
t = time.perf_counter()
for _ in range(48):
    y = (pb[3] * 1).sum(); mx.eval(y)
dt2 = (time.perf_counter() - t) * 1e3
print(f"48 layers: with per-call view {dt:.1f} ms, direct bf16 {dt2:.1f} ms  (pool {pool.nbytes/1e6:.0f} MB)")
