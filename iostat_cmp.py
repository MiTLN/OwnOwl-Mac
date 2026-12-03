"""Compare system disk counters (iostat log with epoch stamps) to the engine's own byte counter.
Usage: python3 iostat_cmp.py iostat.log result.json"""
import json, sys
rows = []
for line in open(sys.argv[1]):
    p = line.split()
    if len(p) >= 4 and p[0].replace(".", "").isdigit():
        try:
            rows.append((float(p[0]), float(p[3])))  # epoch, MB/s of first disk (disk0)
        except ValueError:
            pass
r = json.load(open(sys.argv[2]))
for name, v in r.items():
    if name.startswith("_"):
        continue
    sel = [mb for t, mb in rows if v["t_start"] <= t <= v["t_end"] + 1]
    sys_gb = sum(sel) * 1.048576e6 / 1e9  # iostat MB = MiB
    print(f"{name}: engine queued {v['GB_read']} GB, actually read {v.get('GB_read_actual','n/a')} GB vs iostat disk0 {sys_gb:.1f} GB over {len(sel)} s; "
          f"avg {sys_gb/max(1,len(sel)):.2f} GB/s, peak {max(sel)*1.048576/1000 if sel else 0:.2f} GB/s; "
          f"io_wait {v['io_wait_s']} s of decode {v['decode_s']} s ({100*v['io_wait_s']/v['decode_s']:.0f}%)")
