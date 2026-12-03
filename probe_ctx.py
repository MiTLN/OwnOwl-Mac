"""Memory/speed probe for long contexts: peak footprint (kernel) and MLX peak per context length.
Usage: LES_PREFILL_STEP=512 python3 probe_ctx.py <model_dir> <pack> <slots> <ctx1,ctx2,...> [decode_tokens]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
model_dir, pack, slots, ctxs = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(c) for c in sys.argv[4].split(",")]
ndec = int(sys.argv[5]) if len(sys.argv) > 5 else 16
import mlx.core as mx
import les_core as C
import les_metrics as M
eng = C.Engine(model_dir, slots=slots, max_ctx=max(ctxs) + ndec + 64, pack=pack)
base = M.rusage()["phys_footprint"]
print(f"[probe] step {C.PREFILL_STEP}, slots {slots}: after load footprint {base/2**30:.3f} GiB, "
      f"MLX active {mx.get_active_memory()/2**30:.3f} GiB", flush=True)
para = "Paragraph {i}: experts stream from the SSD into a slot pool while the router of the next layer predicts. "
for n in ctxs:
    text, i = "", 0
    while len(eng.tok.encode(text)) < n:
        text += para.format(i=i); i += 1
    ids = eng.chat_ids([{"role": "user", "content": text + "\nSummarise in one sentence."}])
    eng.reset(); mx.reset_peak_memory()
    fs = M.FootprintSampler(0.05).start()
    for kind, st in eng.generate(ids, max_tokens=ndec):
        pass
    fs.stop(); time.sleep(0.1)
    print(f"[probe] ctx {len(ids)}: prefill {st['prefill_tok_s']} tok/s ({st['prefill_s']} s, {st['engine_GB_read']} GB read), "
          f"decode {st['decode_tok_s']} tok/s | footprint sampled peak {fs.peak/2**30:.3f} GiB (+{(fs.peak-base)/2**30:.3f}), "
          f"kernel lifetime peak {M.rusage()['lifetime_max_phys_footprint']/2**30:.3f} GiB, MLX peak {mx.get_peak_memory()/2**30:.3f} GiB", flush=True)
