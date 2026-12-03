"""Repack MoE expert tensors into page-aligned files so F_NOCACHE reads truly bypass the macOS page cache.

macOS honours F_NOCACHE only for page-aligned I/O: reads at unaligned file offsets (all safetensors tensors
here) still land in the unified buffer cache (~88% of pages measured), i.e. hidden RAM outside the process
footprint. This copies every `.switch_mlp.` tensor byte-for-byte into <out>/pack_NNN.bin, each tensor starting
on a 16 KiB boundary, and writes <out>/index.json: "layer|proj|comp" -> [file, base, per_expert_bytes].
Writes are aligned + F_NOCACHE, so building the pack does not fill the cache either.

Usage: python3 make_aligned_pack.py <model_dir> <out_dir>
"""
import fcntl, glob, json, mmap, os, struct, sys, time, zlib

PG = 16384
src_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
index, t0, total = {}, time.time(), 0
for fi, path in enumerate(sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))):
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
    items = [(k, v) for k, v in hd.items() if k != "__metadata__" and (".switch_mlp." in k or ".mlp.experts." in k or ".experts.switch_glu." in k)]
    if not items:
        continue
    fin = os.open(path, os.O_RDONLY); fcntl.fcntl(fin, 48, 1)
    pname = f"pack_{fi:03d}.bin"
    fout = os.open(os.path.join(out, pname), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); fcntl.fcntl(fout, 48, 1)
    pos = 0
    for name, v in sorted(items, key=lambda kv: kv[1]["data_offsets"][0]):
        o0, o1 = v["data_offsets"]; size = o1 - o0; off = 8 + n + o0
        a0 = off - off % PG; a1 = -(-(off + size) // PG) * PG  # aligned window around the tensor
        buf = mmap.mmap(-1, a1 - a0)  # anonymous mapping: page aligned
        mv = memoryview(buf); got = 0
        while got < a1 - a0:
            r = os.preadv(fin, [mv[got:]], a0 + got)
            if r <= 0:
                break
            got += r
        data = mv[off - a0: off - a0 + size]
        crc = zlib.crc32(data)
        E = v["shape"][0]; per = size // E
        stride = -(-per // PG) * PG  # every expert starts on a 16 KiB boundary (gpt-oss: 4147200 B is not)
        padded = stride * E
        wb = mmap.mmap(-1, padded); wmv = memoryview(wb)
        if stride == per:
            wmv[:size] = data
        else:
            for e in range(E):
                wmv[e * stride: e * stride + per] = data[e * per:(e + 1) * per]
        w = 0
        while w < padded:
            w += os.pwrite(fout, wmv[w:], pos + w)
        l = int(name.split("layers.")[1].split(".")[0]); proj, comp = name.split(".")[-2:]
        index[f"{l}|{proj}|{comp}"] = [pname, pos, stride, crc, per]  # file, base, stride, crc of tensor, bytes/expert
        pos += padded; total += size
        del data, mv, wmv; buf.close(); wb.close()
    os.ftruncate(fout, pos); os.close(fout); os.close(fin)
    print(f"{pname}: {pos/1e9:.2f} GB  (total {total/1e9:.1f} GB, {total/1e9/(time.time()-t0):.2f} GB/s)", flush=True)
json.dump(index, open(os.path.join(out, "index.json"), "w"))
print(f"PACK DONE: {len(index)} tensors, {total/1e9:.1f} GB in {time.time()-t0:.0f} s", flush=True)
