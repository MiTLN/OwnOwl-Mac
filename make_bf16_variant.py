"""Build gpt_oss_120b_bf16/: expert tensors byte-copied from the mlx-community MXFP4-Q8 build (identical to
OpenAI's MXFP4 experts), non-expert tensors from the original OpenAI bf16 checkpoint (fetch_bf16_nonexpert.py).
Result = the same weights TUFF serves (openai/gpt-oss-120b: MXFP4 experts, bf16 everything else).
  python3 make_bf16_variant.py gpt_oss_120b nonexpert_bf16.safetensors gpt_oss_120b_bf16"""
import glob, json, os, shutil, struct, sys

src, nonexp, dst = sys.argv[1:4]
os.makedirs(dst, exist_ok=True)
is_expert = lambda n: ".mlp.experts." in n
for f in os.listdir(src):  # tokenizer, templates, generation config
    if not f.endswith(".safetensors") and f not in ("config.json", "model.safetensors.index.json") and os.path.isfile(os.path.join(src, f)):
        shutil.copy2(os.path.join(src, f), dst)
cfg = json.load(open(os.path.join(src, "config.json")))
for k in ("quantization", "quantization_config"):
    if k in cfg:  # keep only the global mxfp4 setting: modules without .scales stay bf16
        cfg[k] = {kk: v for kk, v in cfg[k].items() if kk in ("group_size", "bits", "mode")}
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)

wmap = {}
for i, path in enumerate(sorted(glob.glob(os.path.join(src, "*.safetensors")))):
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
        base = 8 + n
        names = sorted((k for k in hd if k != "__metadata__" and is_expert(k)), key=lambda k: hd[k]["data_offsets"][0])
        if not names:
            continue
        off, out_hdr = 0, {"__metadata__": {"format": "mlx"}}
        for k in names:
            s, e = hd[k]["data_offsets"]
            out_hdr[k] = {"dtype": hd[k]["dtype"], "shape": hd[k]["shape"], "data_offsets": [off, off + e - s]}; off += e - s
        hb = json.dumps(out_hdr, separators=(",", ":")).encode(); hb += b" " * ((8 - len(hb) % 8) % 8)
        name = f"model-experts-{i:05d}.safetensors"  # mlx-lm loads model*.safetensors only
        with open(os.path.join(dst, name), "wb") as o:
            o.write(struct.pack("<Q", len(hb))); o.write(hb)
            for k in names:
                s, e = hd[k]["data_offsets"]; h.seek(base + s); left = e - s
                while left:
                    chunk = h.read(min(left, 64 << 20)); o.write(chunk); left -= len(chunk)
                wmap[k] = name
    print(f"[bf16] {name}: {len(names)} expert tensors, {off / 1e9:.2f} GB", flush=True)
shutil.copy2(nonexp, os.path.join(dst, "model-nonexpert-bf16.safetensors"))
with open(nonexp, "rb") as h:
    n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
for k in hd:
    if k != "__metadata__":
        wmap[k] = "model-nonexpert-bf16.safetensors"
json.dump({"metadata": {}, "weight_map": wmap}, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
print(f"[bf16] done: {len(wmap)} tensors in {dst}")
