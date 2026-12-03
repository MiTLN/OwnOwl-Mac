"""Reproducible LES benchmark: speed, stability, honest memory and honest disk, bit-exactness.

  LES_NATIVE_LIB=les_native5.dylib python3 bench.py <model_dir> --pack <aligned_pack> --budget-gib 16 \
      [--max-ctx 32768] [--tokens 256] [--repeat 2] [--long-ctx 16000] [--verify-layers 0,15,31,47] \
      [--reference ref.json] [--out results.json]

Reports per prompt and summary:
  decode tok/s (mean / min / max / stdev), prefill tok/s, time waiting for SSD,
  footprint peak from the kernel (lifetime max phys_footprint = what Activity Monitor/footprint show),
  bytes read: engine counter vs kernel per-process disk reads vs system iostat,
  page-cache residency of the model files before/after (hidden RAM must stay ~0),
  token/logit reproducibility vs a reference file (and optional block-level bit-exact check).
"""
import argparse, glob, hashlib, json, os, platform, statistics, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--pack", default=None)
ap.add_argument("--budget-gb", type=float, default=0)
ap.add_argument("--budget-gib", type=float, default=0)
ap.add_argument("--slots", type=int, default=0)
ap.add_argument("--max-ctx", type=int, default=32768)
ap.add_argument("--prefetch", type=int, default=0, help="lookahead experts per layer (0 = the model's experts per token)")
ap.add_argument("--threads", type=int, default=32)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--prompts", default="all")
ap.add_argument("--long-ctx", type=int, default=0, help="also run one prompt of ~N tokens")
ap.add_argument("--dialog", action="store_true", help="also run a 3-turn chat that reuses the KV cache between turns")
ap.add_argument("--verify-layers", default="")
ap.add_argument("--reference", default=None, help="json with reference tokens: compared if exists, else written")
ap.add_argument("--out", default=None)
a = ap.parse_args()

if a.verify_layers:
    os.environ["LES_VERIFY"] = a.verify_layers
if a.pack:
    os.environ["LES_PACK"] = a.pack
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import les_core as C
import importlib
E = importlib.import_module(os.environ.get("LES_ENGINE", "les_engine7"))
import les_metrics as M

PROMPTS = {
    "explain_en": "Explain in practical terms how to design a memory hierarchy for serving mixture-of-experts "
                  "language models on a laptop: DRAM, NAND SSD, prefetching and energy.",
    "chat_ru": "Почему небо голубое? Объясни простыми словами и добавь пару интересных фактов о свете.",
    "code_py": "Write a Python function that parses a CSV file of transactions (date, amount, category), "
               "and returns monthly totals per category. Include type hints, error handling and a short test.",
    "math": "A train leaves city A at 9:00 at 80 km/h, another leaves city B, 300 km away, at 10:00 at 100 km/h "
            "towards A. When and where do they meet? Show the reasoning step by step.",
    "json_extract": "Extract all people, companies and dates from this text as JSON with keys people, companies, "
                    "dates: 'On 3 March 2025 Maria Lopez joined Northwind Labs as CTO, after eight years at "
                    "Contoso; the deal was announced by CEO Tom Becker on 10 March.'",
    "translate": "Translate to German and French, keeping the tone: 'Thanks for your patience - the update is "
                 "rolling out today and should fix the sync issue you reported last week.'",
    "creative_ru": "Напиши короткий рассказ (8-10 предложений) о маяке, который научился разговаривать с кораблями.",
    "plan": "I have 6 weeks to prepare for a half marathon, currently running 15 km per week. Give me a "
            "week-by-week plan with rest days and one sentence of rationale per week.",
}
names = list(PROMPTS) if a.prompts == "all" else a.prompts.split(",")


def long_prompt(eng, n):
    para = ("Section {i}. The storage subsystem streams expert weights from the SSD into a fixed pool of slots; "
            "a lookahead router predicts the next layer's experts while the current layer computes, and a "
            "per-layer cache keeps the experts of recent tokens. Measurements are taken with page-aligned "
            "direct reads so that the operating system cache cannot hide memory. ")
    text, i = "", 0
    while len(eng.tok.encode(text)) < n:
        text += para.format(i=i); i += 1
    return text + "\n\nQuestion: summarise the document above in three sentences and say how many sections it has."


def model_files():
    fs = glob.glob(os.path.join(a.model_dir, "*.safetensors"))
    if a.pack:
        fs += glob.glob(os.path.join(a.pack, "*.bin"))
    return fs


io = M.IostatSampler().start()
fp = M.FootprintSampler().start()
pc0 = M.page_cache_resident(model_files())
budget = a.budget_gib * 2**30 if a.budget_gib else a.budget_gb * 1e9
eng = C.Engine(a.model_dir, budget_bytes=budget, slots=a.slots, max_ctx=a.max_ctx,
               prefetch=a.prefetch, threads=a.threads)
print(f"[bench] plan: {json.dumps(eng.plan)}", flush=True)
print(f"[bench] after load: footprint {M.rusage()['phys_footprint']/2**30:.2f} GiB", flush=True)

jobs = [(n, eng.chat_ids([{"role": "user", "content": PROMPTS[n]}])) for n in names]
if a.long_ctx:
    jobs.append((f"long_{a.long_ctx}", eng.chat_ids([{"role": "user", "content": long_prompt(eng, a.long_ctx)}])))
    jobs.append((f"after_long:{jobs[0][0]}", jobs[0][1]))  # short prompt again: the pool must grow back
DIALOG = ["Give me three ideas for a weekend trip near mountains.", "Pick the second idea and make a one-day plan.",
          "Now shorten that plan to three bullet points."]
dialog_msgs = []


def dialog_ids(turn, prev_text):
    if turn > 0:
        dialog_msgs.append({"role": "assistant", "content": prev_text})
    dialog_msgs.append({"role": "user", "content": DIALOG[turn]})
    return eng.chat_ids(list(dialog_msgs))


if a.dialog:  # multi-turn chat with prefix KV reuse between turns (same scheme in the reference run)
    for t in range(len(DIALOG)):
        jobs.append((f"dialog_t{t + 1}", ("dialog", t)))

REF_IDS = {}
if a.reference and os.path.exists(a.reference):
    REF_IDS = {k: v["ids"] for k, v in json.load(open(a.reference)).items() if isinstance(v, dict) and "ids" in v}
    jobs = [(n, REF_IDS.get(n, ids) if not isinstance(ids, tuple) else ids) for n, ids in jobs]
    print(f"[bench] using {len(REF_IDS)} frozen input id lists from the reference", flush=True)
results, outputs = [], {}
for rep in range(a.repeat):
    prev_text = ""
    for name, ids in jobs:
        if isinstance(ids, tuple):  # dialog turn: built from the previous answer, KV of the history is reused
            turn = ids[1]
            if turn == 0:
                eng.reset(); dialog_msgs.clear()
            ids = REF_IDS.get(name) or dialog_ids(turn, prev_text)
        else:
            eng.reset()  # no KV reuse between prompts: each prompt is measured cold (expert cache stays warm)
        toks, digest = [], hashlib.sha256()

        def hook(lg):
            digest.update(bytes(memoryview(lg.astype(mx.float32))))

        for kind, v in eng.generate(ids, max_tokens=a.tokens, logits_hook=hook):
            if kind == "token":
                toks.append(v)
            else:
                st = v
        gb_sys, nsec = io.gb_between(st["t_start"], st["t_end"])
        st.update({"prompt": name, "repeat": rep, "iostat_GB": round(gb_sys, 2), "logits_sha256": digest.hexdigest()[:16]})
        results.append(st)
        prev_text = eng.tok.decode(toks, skip_special_tokens=True)  # templates reject raw channel/control tags
        outputs.setdefault(name, {"tokens": toks, "logits_sha256": st["logits_sha256"], "ids": list(map(int, ids))})
        if outputs[name]["tokens"] != toks:
            st["same_as_rep0"] = False
        print(f"[bench] {name} rep{rep}: decode {st['decode_tok_s']} tok/s, prefill {st['prefill_tok_s']} tok/s "
              f"({st['prompt_tokens']} tok), {st['GB_per_token']} GB/tok, SSD wait {st['io_wait_pct']}%, "
              f"read engine {st['engine_GB_read']} / process {st['process_GB_read']} / iostat {st['iostat_GB']} GB, "
              f"footprint peak {st['footprint_peak_GiB']} GiB, slots {st.get('slots_active')} "
              f"(ext {st.get('ext_slots')}, resize {st.get('pool_resize_s')}s)", flush=True)

fp.stop(); io.stop()
pc1 = M.page_cache_resident(model_files())
dec = [r["decode_tok_s"] for r in results if not r["prompt"].startswith(("long_", "after_long"))]
ref_cmp = None
if a.reference:
    if os.path.exists(a.reference):
        ref = json.load(open(a.reference))
        rk = lambda n: n.split(":")[-1]
        ref_cmp = {n: {"tokens_identical": ref[rk(n)]["tokens"][:len(o["tokens"])] == o["tokens"][:len(ref[rk(n)]["tokens"])],
                       "logits_identical": ref[rk(n)].get("logits_sha256") == o["logits_sha256"]}
                   for n, o in outputs.items() if rk(n) in ref}
    else:
        json.dump(outputs, open(a.reference, "w"))
        ref_cmp = "reference written"
summary = {
    "machine": platform.platform(), "model": os.path.basename(a.model_dir.rstrip("/")), "plan": eng.plan,
    "decode_tok_s": {"mean": round(statistics.mean(dec), 2), "min": min(dec), "max": max(dec),
                     "stdev": round(statistics.pstdev(dec), 2), "n": len(dec)},
    "footprint_peak_GiB": round(M.rusage()["lifetime_max_phys_footprint"] / 2**30, 3),
    "footprint_peak_GB": round(M.rusage()["lifetime_max_phys_footprint"] / 1e9, 3),
    "GB_read": {"engine": round(sum(r["engine_GB_read"] for r in results), 1),
                "process_kernel": round(sum(r["process_GB_read"] for r in results), 1),
                "iostat_disk0": round(sum(r["iostat_GB"] for r in results), 1), "iostat_ok": io.ok},
    "page_cache_model_files_GB": {"before": round(pc0[0] / 1e9, 2), "after": round(pc1[0] / 1e9, 2),
                                  "of_total": round(pc1[1] / 1e9, 1)},
    "reference": ref_cmp,
    "verify": dict(E.VSTAT) if E.VERIFY_ORIG else None,
    "prefetch_filter": {"min_p": E.PF_MINP, "keep": E.PF_KEEP, **dict(E.PFSTAT)} if E.PF_MINP else None,
    "runs": results,
}
print("[bench] SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "runs"}, ensure_ascii=False), flush=True)
out = a.out or f"review/bench_{summary['model']}_{int(time.time())}.json"
json.dump(summary, open(out, "w"), indent=1, ensure_ascii=False)
print(f"[bench] saved {out}", flush=True)
