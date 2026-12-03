"""One method for any OpenAI-compatible local engine: same requests, same external meters.

  python3 compare_engines.py --url http://127.0.0.1:8765 --model gpt-oss-120b --proc les_server.py \
      --model-files 'pack_gpt_oss_120b/*.bin' --tag ours --out review/cmp_ours.json
  python3 compare_engines.py --url http://127.0.0.1:8080 --model gpt-oss-120b --proc TUFF.app \
      --model-files "$HOME/Library/Application Support/TUFF/Models/gpt-oss-120b.gturbo/**" --tag tuff --out review/cmp_tuff.json

Per request (streaming, greedy, fixed max_tokens): time to first token, decode tok/s (completion tokens after
the first / time after the first), prefill tok/s (prompt tokens / time to first token), the summed kernel
phys_footprint of every process of the engine (sampled every 0.2 s: mean and peak during the request),
system disk reads (iostat disk0), the generated text. Before/after the run: page-cache residency of the
engine's model files (mincore) and macOS file-backed pages, so memory hidden in the file cache is visible."""
import argparse, glob, json, os, subprocess, sys, threading, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import les_metrics as M
import sysmem

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--proc", required=True, help="substring of the command line of the engine's processes")
ap.add_argument("--model-files", default="", help="glob of the engine's model files (page-cache check)")
ap.add_argument("--tag", required=True)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--long-tokens", type=int, default=6000, help="approximate size of the long prompt (0 = skip)")
ap.add_argument("--extra", default="{}", help="extra JSON fields for every request body")
ap.add_argument("--out", required=True)
ap.add_argument("--sys-baseline", default="", help="idle baseline from sysmem.py (system-wide memory deltas)")
a = ap.parse_args()
EXTRA = json.loads(a.extra)

from compare_engines_data import PROMPTS, long_prompt


def engine_pids():
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    return [int(l.split(None, 1)[0]) for l in out.splitlines()
            if a.proc in l and int(l.split(None, 1)[0]) != me and "compare_engines" not in l]


class Mem:
    def __init__(self):
        self.cur = self.peak = 0; self.series = []; self._stop = False; self.pids = engine_pids()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n = 0
        while not self._stop:
            if n % 25 == 0:
                self.pids = engine_pids() or self.pids  # engines may spawn a model host on first request
            n += 1
            fp = sum(M.rusage(p).get("phys_footprint", 0) for p in self.pids)
            self.cur, self.peak = fp, max(self.peak, fp)
            self.series.append((time.time(), fp))
            time.sleep(0.2)

    def window(self, t0, t1):
        v = [f for t, f in self.series if t0 <= t <= t1]
        return (max(v) if v else 0), (sum(v) / len(v) if v else 0)


def file_backed_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pg = 16384
    for l in out.splitlines():
        if l.startswith("File-backed pages"):
            return int(l.split(":")[1].strip().rstrip(".")) * pg / 1e9
    return None


def cache_gb():
    if not a.model_files:
        return None
    fs = [f for g in a.model_files.split(";") for f in glob.glob(os.path.expanduser(g), recursive=True) if os.path.isfile(f)]
    if not fs:
        return None
    r, t = M.page_cache_resident(fs)
    return {"resident_GB": round(r / 1e9, 2), "files_GB": round(t / 1e9, 1), "files": len(fs)}


def run(name, content, max_tokens):
    body = {"model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, **EXTRA}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; text = reasoning = ""; usage = None; n_chunks = 0; last = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data); last = ev
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    if t_first is None:
                        t_first = time.time()
                    n_chunks += 1
                text += d.get("content") or ""
                reasoning += d.get("reasoning_content") or d.get("reasoning") or ""
    t1 = time.time()
    pt = (usage or {}).get("prompt_tokens"); ct = (usage or {}).get("completion_tokens") or n_chunks
    peak, mean = mem.window(t0, t1)
    gb, _ = io.gb_between(t0, t1)
    rec = {"prompt": name, "prompt_tokens": pt, "completion_tokens": ct, "usage_from_server": usage is not None,
           "ttft_s": round(t_first - t0, 2) if t_first else None,
           "prefill_tok_s": round(pt / (t_first - t0), 1) if (pt and t_first) else None,
           "decode_tok_s": round((ct - 1) / (t1 - t_first), 2) if (t_first and ct > 1 and t1 > t_first) else None,
           "total_s": round(t1 - t0, 1), "footprint_peak_GiB": round(peak / 2**30, 3),
           "footprint_mean_GiB": round(mean / 2**30, 3), "disk_read_GB": round(gb, 2), "system_memory": SYS.window(t0, t1),
           "text": text, "reasoning": reasoning, "last_event": last}
    print(f"[{a.tag}] {name:14s} prompt {pt} tok, out {ct} tok | TTFT {rec['ttft_s']} s | prefill {rec['prefill_tok_s']} | "
          f"decode {rec['decode_tok_s']} tok/s | footprint peak {rec['footprint_peak_GiB']} GiB | disk {rec['disk_read_GB']} GB",
          flush=True)
    return rec


fb0, pc0 = file_backed_gb(), cache_gb()
io = M.IostatSampler().start()
SYS = sysmem.Sampler(json.load(open(a.sys_baseline)) if a.sys_baseline else None)
mem = Mem()
print(f"[{a.tag}] engine pids {mem.pids}, footprint now {mem.cur / 2**30:.2f} GiB, file-backed {fb0} GB, model files in cache {pc0}", flush=True)
t_all = time.time()
runs = [run("warmup", "Say hello in one short sentence.", 16)]
for n, p in PROMPTS.items():
    runs.append(run(n, p, a.tokens))
if a.long_tokens:
    runs.append(run(f"long_{a.long_tokens}", long_prompt(a.long_tokens), 64))
    runs.append(run("after_long", PROMPTS["explain_en"], a.tokens))
time.sleep(2)
fb1, pc1 = file_backed_gb(), cache_gb()
io.stop(); mem._stop = True
main = [r for r in runs if r["prompt"] in PROMPTS and r["decode_tok_s"]]
dec = [r["decode_tok_s"] for r in main]
SYS.stop()
summary = {"system_memory": SYS.window(), "sys_baseline": SYS.base, 
    "tag": a.tag, "url": a.url, "model": a.model, "minutes": round((time.time() - t_all) / 60, 1),
    "decode_tok_s": {"mean": round(sum(dec) / len(dec), 2), "min": min(dec), "max": max(dec), "n": len(dec)} if dec else None,
    "ttft_s_mean": round(sum(r["ttft_s"] for r in main) / len(main), 2) if main else None,
    "footprint_peak_GiB": round(mem.peak / 2**30, 3),
    "footprint_lifetime_max_GiB": round(sum(M.rusage(p).get("lifetime_max_phys_footprint", 0) for p in mem.pids) / 2**30, 3),
    "disk_read_GB_total": round(sum(r["disk_read_GB"] for r in runs), 1),
    "file_backed_GB": {"before": fb0, "after": fb1},
    "model_files_in_page_cache": {"before": pc0, "after": pc1},
    "engine_pids": mem.pids,
}
print(f"[{a.tag}] SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
json.dump({"summary": summary, "runs": runs}, open(a.out, "w"), indent=1, ensure_ascii=False)
