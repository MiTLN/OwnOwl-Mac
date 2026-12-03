"""System-wide memory from vm_stat (+ swap), sampled once a second, compared with an idle baseline.

used   = app (anonymous - purgeable) + wired + compressor  (what Activity Monitor calls "Memory Used")
cache  = file-backed + purgeable                            ("Cached Files")
free   = free + speculative
Extra physical RAM taken by an engine is reported three ways against the idle baseline:
  d_used (non-reclaimable), d_cache (file cache the engine pulled in), d_taken = baseline free - min free."""
import json, re, subprocess, sys, threading, time

PG = 16384
KEYS = {"Pages free": "free", "Pages speculative": "speculative", "Pages active": "active", "Pages inactive": "inactive",
        "Pages wired down": "wired", "Pages purgeable": "purgeable", "File-backed pages": "file_backed",
        "Anonymous pages": "anonymous", "Pages occupied by compressor": "compressor"}


def snapshot():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    v = {}
    for line in out.splitlines():
        k, _, n = line.partition(":")
        if k.strip() in KEYS:
            v[KEYS[k.strip()]] = int(n.strip().rstrip(".")) * PG / 2**30
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", sw)
    pl = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout.strip()
    s = {"pressure": int(pl) if pl.isdigit() else None,  # 1 normal, 2 warning, 4 critical
         "used": v["anonymous"] - v["purgeable"] + v["wired"] + v["compressor"],
         "cache": v["file_backed"] + v["purgeable"], "free": v["free"] + v["speculative"],
         "wired": v["wired"], "compressor": v["compressor"], "swap_used": float(m.group(1)) / 1024 if m else None}
    return {k: round(x, 3) if isinstance(x, float) else x for k, x in s.items()}


def baseline(seconds=10):
    xs = []
    for _ in range(seconds):
        xs.append(snapshot()); time.sleep(1)
    return {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0] if xs[0][k] is not None}


class Sampler:
    def __init__(self, base):
        self.base, self.series, self._stop = base, [], False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop:
            self.series.append((time.time(), snapshot())); time.sleep(1)

    def stop(self):
        self._stop = True

    def window(self, t0=0, t1=1e18):
        s = [x for t, x in self.series if t0 <= t <= t1 + 1]
        if not s or not self.base:
            return None
        b = self.base
        return {"d_used_GiB_max": round(max(x["used"] for x in s) - b["used"], 2),
                "d_cache_GiB_max": round(max(x["cache"] for x in s) - b["cache"], 2),
                "d_taken_GiB": round(b["free"] - min(x["free"] for x in s), 2),
                "compressor_GiB_max": max(x["compressor"] for x in s),
                "swap_used_GiB_max": max((x["swap_used"] or 0) for x in s),
                "pressure_max": max((x.get("pressure") or 0) for x in s),
                "pressure_warn_s": sum(1 for x in s if (x.get("pressure") or 0) >= 2),
                "swap_growth_GiB": round(max((x["swap_used"] or 0) for x in s) - (b.get("swap_used") or 0), 3)}


if __name__ == "__main__":  # python3 sysmem.py baseline.json  -> writes an idle baseline
    b = baseline(); b["t"] = time.time()
    json.dump(b, open(sys.argv[1], "w")); print("[sysmem] baseline", json.dumps(b))
