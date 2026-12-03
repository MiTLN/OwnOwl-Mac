"""Same prompts and external meters as compare_engines.py, for TUFF through its CLI (one process per prompt).
TUFF's server caps GPT-OSS 120B to 4 expert slots on this Mac; the CLI accepts explicit settings.
  python3 tuff_cli_bench.py --out review/cmp_tuff_cli.json [-- extra tuff prompt flags]"""
import argparse, glob, json, os, re, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import les_metrics as M
import sysmem
from compare_engines_data import PROMPTS, long_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--sys-baseline", default="", help="idle baseline from sysmem.py (system-wide memory deltas)")
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--long-tokens", type=int, default=6000)
ap.add_argument("--flags", default="--expert-cache-slots 16 --prefill on --max-context 16384 --temperature 0 --thinking on --reasoning medium")
a = ap.parse_args()
MODEL_FILES = os.path.expanduser("~/Library/Application Support/TUFF/Models/gpt-oss-120b.gturbo/**")
FOOT = re.compile(r"\[stop=(\S+) prefill=(\d+)tok/([\d.]+)s new=(\d+)tok decode=([\d.]+)s tok/s=([\d.]+)\]")


def pids_of(root):
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids = {}
    for l in out.split("\n"):
        if l.strip():
            p, pp = map(int, l.split())
            kids.setdefault(pp, []).append(p)
    res, st = [], [root]
    while st:
        p = st.pop(); res.append(p); st += kids.get(p, [])
    return res


def cache_gb():
    fs = [f for f in glob.glob(MODEL_FILES, recursive=True) if os.path.isfile(f)]
    r, t = M.page_cache_resident(fs)
    return {"resident_GB": round(r / 1e9, 2), "files_GB": round(t / 1e9, 1), "files": len(fs)}


def file_backed_gb():
    for l in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
        if l.startswith("File-backed pages"):
            return round(int(l.split(":")[1].strip().rstrip(".")) * 16384 / 1e9, 2)


def run(name, text, max_new):
    cmd = ["tuff", "prompt", text, "--model", "gpt-oss-120b", "--max-new", str(max_new)] + a.flags.split()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp")
    peak, series, stop = [0], [], [False]

    def sample():
        while not stop[0]:
            fp = sum(M.rusage(q).get("phys_footprint", 0) for q in pids_of(p.pid))
            peak[0] = max(peak[0], fp); series.append(fp)
            time.sleep(0.2)
    th = threading.Thread(target=sample, daemon=True); th.start()
    out = p.communicate()[0]
    t1 = time.time(); stop[0] = True; th.join()
    m = FOOT.search(out)
    gb, _ = io.gb_between(t0, t1)
    rec = {"prompt": name, "wall_s": round(t1 - t0, 1), "footprint_peak_GiB": round(peak[0] / 2**30, 3),
           "disk_read_GB": round(gb, 2), "system_memory": SYS.window(t0, t1), "output": out[-6000:]}
    if m:
        stp, pt, ps, nt, ds, tps = m.groups()
        rec.update({"stop": stp, "prompt_tokens": int(pt), "prefill_s": float(ps), "prefill_tok_s": round(int(pt) / float(ps), 1),
                    "completion_tokens": int(nt), "decode_s": float(ds), "decode_tok_s": float(tps),
                    "load_and_other_s": round(t1 - t0 - float(ps) - float(ds), 1)})
    print(f"[tuff] {name:14s} prompt {rec.get('prompt_tokens')} tok, out {rec.get('completion_tokens')} tok | prefill "
          f"{rec.get('prefill_s')} s ({rec.get('prefill_tok_s')} tok/s) | decode {rec.get('decode_tok_s')} tok/s | "
          f"load+other {rec.get('load_and_other_s')} s | footprint peak {rec['footprint_peak_GiB']} GiB | disk {rec['disk_read_GB']} GB", flush=True)
    return rec


fb0, pc0 = file_backed_gb(), cache_gb()
io = M.IostatSampler().start()
SYS = sysmem.Sampler(json.load(open(a.sys_baseline)) if a.sys_baseline else None)
print(f"[tuff] flags: {a.flags}; file-backed {fb0} GB; model files in cache {pc0}", flush=True)
t_all = time.time()
runs = [run("warmup", "Say hello in one short sentence.", 16)]
for n, txt in PROMPTS.items():
    runs.append(run(n, txt, a.tokens))
if a.long_tokens:
    runs.append(run(f"long_{a.long_tokens}", long_prompt(a.long_tokens), 64))
fb1, pc1 = file_backed_gb(), cache_gb()
io.stop()
main = [r for r in runs if r["prompt"] in PROMPTS and r.get("decode_tok_s")]
dec = [r["decode_tok_s"] for r in main]
SYS.stop()
summary = {"system_memory": SYS.window(), "sys_baseline": SYS.base, "engine": "TUFF 10.2.2 CLI", "flags": a.flags, "minutes": round((time.time() - t_all) / 60, 1),
           "decode_tok_s": {"mean": round(sum(dec) / len(dec), 2), "min": min(dec), "max": max(dec), "n": len(dec)} if dec else None,
           "footprint_peak_GiB": max(r["footprint_peak_GiB"] for r in runs),
           "disk_read_GB_total": round(sum(r["disk_read_GB"] for r in runs), 1),
           "file_backed_GB": {"before": fb0, "after": fb1}, "model_files_in_page_cache": {"before": pc0, "after": pc1}}
print("[tuff] SUMMARY " + json.dumps(summary), flush=True)
json.dump({"summary": summary, "runs": runs}, open(a.out, "w"), indent=1, ensure_ascii=False)
