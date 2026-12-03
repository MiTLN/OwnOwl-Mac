"""Copy the model snapshot to a new folder with F_NOCACHE on the writes, so the copy
is NOT in the macOS file cache. Reads of the copy with F_NOCACHE then really hit the SSD.
Usage: python3 cold_copy.py <snapshot_dir> <dest_dir>"""
import fcntl, os, shutil, sys, time

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
t = time.perf_counter(); total = 0
for name in sorted(os.listdir(src)):
    s = os.path.join(src, name)
    if os.path.isdir(s):
        continue
    d = os.path.join(dst, name)
    if not name.endswith(".safetensors"):
        shutil.copyfile(s, d); continue
    fi = os.open(s, os.O_RDONLY); fcntl.fcntl(fi, 48, 1)
    fo = os.open(d, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); fcntl.fcntl(fo, 48, 1)
    while True:
        b = os.read(fi, 64 * 2**20)
        if not b:
            break
        os.write(fo, b); total += len(b)
    os.fsync(fo); os.close(fo); os.close(fi)
    print(f"{name}: done", flush=True)
print(f"copied {total/2**30:.2f} GiB in {time.perf_counter()-t:.1f}s -> {dst}")
