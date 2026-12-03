"""Download only the non-expert tensors (bf16: embeddings, attention, router, norms, lm_head) of the original
openai/gpt-oss-120b checkpoint with HTTP range requests (~4.3 GB instead of 65 GB), into one safetensors file.
  python3 fetch_bf16_nonexpert.py <out.safetensors> [--rev <commit>]"""
import argparse, json, struct, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rev", default="b5c939de8f754692c1647ca79fbf85e8c1e70f8a")  # pinned commit
a = ap.parse_args()
BASE = f"https://huggingface.co/openai/gpt-oss-120b/resolve/{a.rev}/"


def get(path, start=None, end=None, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(BASE + path, headers={"User-Agent": "moe-bench/0.1"})
            if start is not None:
                req.add_header("Range", f"bytes={start}-{end}")
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            print(f"  retry {t + 1}: {e}", flush=True); time.sleep(2 + 3 * t)
    raise SystemExit(f"failed: {path} {start}-{end}")


is_expert = lambda n: ".mlp.experts." in n
wmap = json.loads(get("model.safetensors.index.json"))["weight_map"]
shards = sorted({f for n, f in wmap.items() if not is_expert(n)})
tensors, blobs = {}, []
t0, total = time.time(), 0
for sh in shards:
    hlen = struct.unpack("<Q", get(sh, 0, 7))[0]
    hdr = json.loads(get(sh, 8, 8 + hlen - 1))
    names = sorted((n for n in hdr if n != "__metadata__" and not is_expert(n)), key=lambda n: hdr[n]["data_offsets"][0])
    # merge neighbouring ranges (gap < 1 MiB) to keep the number of requests small
    groups = []
    for n in names:
        s, e = hdr[n]["data_offsets"]
        if groups and s - groups[-1][1] < 2**20:
            groups[-1][1] = max(groups[-1][1], e); groups[-1][2].append(n)
        else:
            groups.append([s, e, [n]])
    for s, e, ns in groups:
        data = get(sh, 8 + hlen + s, 8 + hlen + e - 1)
        total += len(data)
        for n in ns:
            ts, te = hdr[n]["data_offsets"]
            tensors[n] = {"dtype": hdr[n]["dtype"], "shape": hdr[n]["shape"], "blob": data[ts - s: te - s]}
    print(f"[fetch] {sh}: {len(names)} tensors, total {total / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)

# write safetensors
off, header = 0, {"__metadata__": {"source": f"openai/gpt-oss-120b@{a.rev}", "content": "non-expert tensors only"}}
order = sorted(tensors)
for n in order:
    b = tensors[n]["blob"]
    header[n] = {"dtype": tensors[n]["dtype"], "shape": tensors[n]["shape"], "data_offsets": [off, off + len(b)]}
    off += len(b)
hb = json.dumps(header, separators=(",", ":")).encode()
hb += b" " * ((8 - len(hb) % 8) % 8)
with open(a.out, "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for n in order:
        f.write(tensors[n]["blob"])
print(f"[fetch] wrote {a.out}: {len(order)} tensors, {off / 1e9:.2f} GB, dtypes {sorted({t['dtype'] for t in tensors.values()})}")
