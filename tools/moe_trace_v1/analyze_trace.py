#!/usr/bin/env python3
"""Read-only summary of MoE expert calls; never estimates physical SSD bytes."""
import argparse
import collections
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", nargs="?", default="mac_moe_trace")
    args = p.parse_args()
    root = Path(args.directory)
    paths = sorted(root.glob("moe_trace_*.jsonl"))
    if not paths:
        raise SystemExit(f"No moe_trace_*.jsonl in {root}")
    n = 0
    hits = misses = logical_bytes = 0
    read_ms = get_ms = 0.0
    freq = collections.Counter()
    per_layer = collections.defaultdict(lambda: [0, 0])
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate a partial last line after interruption
                n += 1
                h, m = row["hits"], row["misses"]
                hits += h
                misses += m
                logical_bytes += row["requested_read_bytes"]
                read_ms += row["read_wall_ms"]
                get_ms += row["get_wall_ms"]
                per_layer[row["layer"]][0] += h
                per_layer[row["layer"]][1] += m
                freq.update((row["layer"], int(e)) for e in row["experts"])
    total = hits + misses
    print(f"Files: {len(paths)} | ExpertStore.get calls: {n}")
    print(f"Expert requests: {total:,} | hits: {hits:,} | misses: {misses:,}")
    print(f"Hit rate: {hits/total*100:.2f}%" if total else "Hit rate: n/a")
    print(f"Logical file bytes returned on misses: {logical_bytes/1024**3:.3f} GiB")
    print("Not a measurement of physical SSD I/O (macOS can cache file pages).")
    print(f"Sum of read stages: {read_ms/1000:.2f} s | get calls: {get_ms/1000:.2f} s")
    print("Top 10 requested experts:")
    for (layer, expert), count in freq.most_common(10):
        print(f"  {layer} / expert {expert}: {count}")
    print("Top 5 layer miss rates:")
    for layer, (h, m) in sorted(per_layer.items(), key=lambda kv: kv[1][1] / max(1, sum(kv[1])), reverse=True)[:5]:
        print(f"  {layer}: {m/(h+m)*100:.1f}% ({m}/{h+m})")


if __name__ == "__main__":
    main()
