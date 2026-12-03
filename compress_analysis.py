"""How compressible are the expert weights *losslessly*?
Samples random experts from the checkpoint and measures, per component:
  - Shannon entropy (order-0) of 4-bit codes and of bytes -> theoretical limit for a simple entropy coder
  - order-1 entropy of 4-bit codes (code given previous code in the same row)
  - real codecs: zlib, lzma, (zstd if installed), with and without byte-plane shuffling
Usage: python3 compress_analysis.py <snapshot_dir> [n_experts]
"""
import glob, json, lzma, os, random, struct, sys, time, zlib
import numpy as np

D = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
try:
    import zstandard as zstd
except Exception:
    zstd = None

tensors = []
for p in sorted(glob.glob(os.path.join(D, "*.safetensors"))):
    with open(p, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
    for k, v in hd.items():
        if k != "__metadata__" and "switch_mlp" in k:
            o0, o1 = v["data_offsets"]
            tensors.append((p, 8 + n + o0, (o1 - o0) // v["shape"][0], v["dtype"], k, v["shape"]))
by_layer = {}
for t in tensors:
    by_layer.setdefault(t[4].split(".switch_mlp")[0], []).append(t)
rng = random.Random(3)
layers = sorted(by_layer)


def H(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


stats = {}
def add(kind, key, val):
    stats.setdefault(kind, {}).setdefault(key, []).append(val)

fhs = {}
for i in range(N):
    layer = rng.choice(layers); e = rng.randrange(128)
    for path, off, per, dt, name, shape in by_layer[layer]:
        fh = fhs.setdefault(path, open(path, "rb"))
        fh.seek(off + e * per); raw = fh.read(per)
        comp = name.split(".")[-1]
        kind = "weight(U32,4bit)" if comp == "weight" else f"{comp}(BF16)"
        add(kind, "bytes", len(raw))
        a = np.frombuffer(raw, dtype=np.uint8)
        add(kind, "H_byte", H(np.bincount(a, minlength=256)))
        if comp == "weight":
            # MLX packs 8 x 4-bit codes per uint32, low nibble first
            nib = np.empty(a.size * 2, dtype=np.uint8); nib[0::2] = a & 15; nib[1::2] = a >> 4
            add(kind, "H_nibble", H(np.bincount(nib, minlength=16)))
            pair = nib[:-1].astype(np.int32) * 16 + nib[1:]
            joint = np.bincount(pair, minlength=256).reshape(16, 16)
            add(kind, "H_nibble_order1", H(joint.ravel()) - H(joint.sum(1)))
            if i == 0:
                add(kind, "nibble_hist", (np.bincount(nib, minlength=16) / nib.size).round(4).tolist())
        else:
            b = np.frombuffer(raw, dtype=np.uint16)
            hi = (b >> 8).astype(np.uint8); lo = (b & 255).astype(np.uint8)
            add(kind, "H_hi_byte", H(np.bincount(hi, minlength=256)))
            add(kind, "H_lo_byte", H(np.bincount(lo, minlength=256)))
            shuffled = hi.tobytes() + lo.tobytes()
            add(kind, "zlib6_shuffled", len(zlib.compress(shuffled, 6)) / len(raw))
        t = time.perf_counter(); z = zlib.compress(raw, 6); add(kind, "zlib6", len(z) / len(raw))
        t = time.perf_counter(); zlib.decompress(z); add(kind, "zlib_dec_GBps", len(raw) / (time.perf_counter() - t) / 1e9)
        if i < 16:
            add(kind, "lzma", len(lzma.compress(raw, preset=6)) / len(raw))
        if zstd:
            c = zstd.ZstdCompressor(level=19).compress(raw); add(kind, "zstd19", len(c) / len(raw))
            t = time.perf_counter(); zstd.ZstdDecompressor().decompress(c)
            add(kind, "zstd_dec_GBps", len(raw) / (time.perf_counter() - t) / 1e9)

total = sum(sum(v["bytes"]) for v in stats.values())
print(f"sampled {N} experts, {total/2**20:.1f} MiB, zstd={'yes' if zstd else 'no'}")
best_total = 0.0
for kind, d in stats.items():
    share = sum(d["bytes"]) / total
    print(f"\n[{kind}]  share of expert bytes: {share*100:.1f}%")
    for k, v in d.items():
        if k in ("bytes",): continue
        if k == "nibble_hist": print(f"  {k}: {v[0]}"); continue
        print(f"  {k:18s} mean={np.mean(v):.4f}")
    if "H_nibble" in d:
        ratio = min(np.mean(d["H_nibble_order1"]), np.mean(d["H_nibble"])) / 4
    else:
        ratio = (np.mean(d["H_hi_byte"]) + np.mean(d["H_lo_byte"])) / 16
    best_total += share * ratio
    print(f"  -> entropy-coder limit for this part: {ratio*100:.1f}% of original size")
print(f"\nEntropy-coding limit for a whole expert: {best_total*100:.1f}% of original "
      f"(read speedup x{1/best_total:.2f} at the same SSD speed)")
