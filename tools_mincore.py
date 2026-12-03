import ctypes, mmap, os, glob, sys
libc = ctypes.CDLL(None)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PG = 16384
tot = res = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.safetensors") + glob.glob(sys.argv[1] + "/*.bin")):
    sz = os.path.getsize(f)
    fd = os.open(f, os.O_RDONLY)
    m = mmap.mmap(fd, sz, prot=mmap.PROT_READ)
    addr = ctypes.addressof(ctypes.c_char.from_buffer_copy(b"\0"))  # placeholder
    buf = (ctypes.c_char * 1).from_buffer(bytearray(1))
    # get mapping address via ctypes on the mmap object
    ptr = ctypes.c_void_p.from_buffer(m) if False else None
    import numpy as np
    a = np.frombuffer(m, dtype=np.uint8)
    base = a.ctypes.data
    n = (sz + PG - 1) // PG
    vec = ctypes.create_string_buffer(n)
    r = libc.mincore(ctypes.c_void_p(base), sz, vec)
    c = sum(1 for b in vec.raw if b & 1)
    tot += n; res += c
    del a; m.close(); os.close(fd)
print(f"{sys.argv[1]}: resident in page cache {res*PG/1e9:.2f} GB of {tot*PG/1e9:.2f} GB ({100*res/tot:.1f}%)")
