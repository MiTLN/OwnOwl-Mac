import os, time, numpy as np, mlx.core as mx
a = mx.zeros((1024,), dtype=mx.uint32); mx.eval(a)
m = memoryview(a)
print("memoryview readonly:", m.readonly, "nbytes", m.nbytes, "format", m.format)
npv = np.frombuffer(m, dtype=np.uint32) if m.readonly else np.asarray(m)
print("np writeable:", npv.flags.writeable)
# try write through memoryview (cast to bytes)
try:
    mb = m.cast("B")
    mb[0:4] = (12345).to_bytes(4, "little")
    print("write via memoryview ok; a[0] =", a[0].item())
except Exception as e:
    print("memoryview write failed:", e)
# try preadv into it
fn = "/tmp/zc_test.bin"
with open(fn, "wb") as f: f.write(np.arange(1024, dtype=np.uint32).tobytes())
fd = os.open(fn, os.O_RDONLY)
try:
    n = os.preadv(fd, [m.cast("B")], 0)
    print("preadv bytes", n, "a[5] =", a[5].item(), "sum ok:", int(mx.sum(a).item()) == sum(range(1024)))
    b = a * 2; mx.eval(b); print("GPU sees new data: b[7] =", b[7].item())
except Exception as e:
    print("preadv failed:", e)
# bfloat16 array memoryview?
c = mx.zeros((8,), dtype=mx.bfloat16); mx.eval(c)
try:
    mc = memoryview(c); print("bf16 memoryview ok", mc.format, mc.readonly)
except Exception as e:
    print("bf16 memoryview failed:", e)
d = mx.zeros((8,), dtype=mx.uint16); mx.eval(d)
print("u16 view->bf16:", d.view(mx.bfloat16).dtype)
