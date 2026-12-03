#!/usr/bin/env python3
"""Private local MoE memory-tiering benchmark on macOS (vLLM Metal).

Runs the *same* model and prompt against separate vLLM servers with resident and
SSD-backed MoE expert cache configs, records timings, token throughput, swap,
errors, and the generated text. Uses only Python standard library.

This is a baseline/feasibility measurement, NOT a demonstration of a novel
cache algorithm or a hardware NPU.
"""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROMPT = (
    "You are an experienced systems engineer. Explain, in practical terms, "
    "how to design a memory hierarchy for serving Mixture-of-Experts language "
    "models, including the roles of DRAM, NAND SSD, expert-cache miss, "
    "prefetching, memory bandwidth, and energy. Give a concise answer."
)


def request_json(url, body=None, timeout=5):
    headers = {"Content-Type": "application/json"}
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def mac_swap_bytes():
    try:
        s = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
        m = re.search(r"used\s*=\s*([\d.]+)([MGK])", s, re.I)
        if m:
            scale = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[m.group(2).upper()]
            return int(float(m.group(1)) * scale)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def resolve_model(api, fallback):
    try:
        payload = request_json(api + "/v1/models", timeout=5)
        ids = [m.get("id") for m in payload.get("data", []) if m.get("id")]
        return ids[0] if ids else fallback
    except Exception:
        return fallback


def wait_ready(url, proc, startup_timeout):
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Server exited while starting; check its .log file")
        try:
            payload = request_json(url + "/v1/models", timeout=2)
            if "data" in payload:
                return
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError(f"Server did not become ready within {startup_timeout}s")


def make_command(args, profile):
    command = [
        "vllm", "serve", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--max-model-len", str(args.context),
        "--max-num-seqs", "1",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--no-enable-prefix-caching",
    ]
    if profile != "resident":
        gb = float(profile.split(":", 1)[1])
        command += ["--additional-config", json.dumps({"moe_expert_offload": {"cache_gb": gb}})]
    if args.extra:
        import shlex
        command += shlex.split(args.extra)
    return command


def timed_completion(api, model, max_tokens, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    start = time.perf_counter()
    result = request_json(api + "/v1/chat/completions", body=body, timeout=900)
    elapsed = time.perf_counter() - start
    usage = result.get("usage") or {}
    generated = result.get("choices", [{}])[0].get("message", {}).get("content") or ""
    count = usage.get("completion_tokens")
    return {
        "elapsed_sec": round(elapsed, 4),
        "completion_tokens": count,
        "prompt_tokens": usage.get("prompt_tokens"),
        "end_to_end_tps": round(count / elapsed, 3) if isinstance(count, (int, float)) and elapsed > 0 else None,
        "text": generated,
        "finish_reason": result.get("choices", [{}])[0].get("finish_reason"),
    }


def stop_server(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        proc.wait(timeout=10)


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark MoE SSD offload on Apple Silicon. Keeps all results local.")
    p.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-4bit")
    p.add_argument("--profiles", default="resident,offload:2,offload:4",
                   help="Comma separated: resident,offload:2,offload:4,offload:8")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--port", type=int, default=18733)
    p.add_argument("--startup-timeout", type=int, default=1800)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    p.add_argument("--out", default="mac_moe_results")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--extra", default="", help="Extra vllm serve args, e.g. '--kv-cache-memory-bytes 268435456'")
    return p.parse_args()


def main():
    args = parse_args()
    if not (1 <= args.trials <= 30 and 16 <= args.max_tokens <= 4096):
        raise SystemExit("Choose trials 1..30 and max-tokens 16..4096")
    if not (0.2 <= args.gpu_memory_utilization <= 0.95):
        raise SystemExit("Choose GPU memory utilization in 0.2..0.95")
    profiles = [x.strip() for x in args.profiles.split(",") if x.strip()]
    for profile in profiles:
        if profile != "resident":
            if not profile.startswith("offload:"):
                raise SystemExit(f"Invalid profile: {profile}")
            try:
                if not (0.2 <= float(profile.split(":", 1)[1]) <= 24):
                    raise ValueError()
            except ValueError:
                raise SystemExit(f"Invalid offload size: {profile}")
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else PROMPT
    if not prompt.strip():
        raise SystemExit("Prompt must not be empty")
    out = Path(args.out)
    if args.dry_run:
        for profile in profiles:
            print(profile, ":", " ".join(make_command(args, profile)))
        return 0
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This benchmark requires an Apple Silicon Mac running macOS")
    if not shutil.which("vllm"):
        raise SystemExit("vllm not found. Install vllm-metal and ensure the vllm command works")
    out.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"
    records = []
    meta = {
        "created_local": dt.datetime.now().astimezone().isoformat(),
        "host": platform.platform(), "model": args.model, "profiles": profiles,
        "trials": args.trials, "max_tokens": args.max_tokens,
        "context": args.context, "prompt": prompt,
        "notes": "Throughput is completion tokens / whole HTTP request elapsed time (includes prefill). Prefix caching disabled. Not NPU power or pure decode tps."
    }
    (out / "experiment.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    for profile in profiles:
        safe_name = profile.replace(":", "_")
        log_path = out / (safe_name + ".log")
        command = make_command(args, profile)
        print("\n== Running", profile, "==", flush=True)
        print(" ".join(command), flush=True)
        swap_before = mac_swap_bytes()
        proc = None
        try:
            with open(log_path, "w", encoding="utf-8") as logfile:
                proc = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT,
                                        start_new_session=True, text=True)
                wait_ready(base_url, proc, args.startup_timeout)
                served_model = resolve_model(base_url, args.model)
                print("Server ready. Warming up...", flush=True)
                timed_completion(base_url, served_model, 32, prompt)
                for trial in range(1, args.trials + 1):
                    result = timed_completion(base_url, served_model, args.max_tokens, prompt)
                    record = {"profile": profile, "trial": trial, "status": "ok", **result,
                              "swap_bytes_before": swap_before,
                              "swap_bytes_after": mac_swap_bytes()}
                    records.append(record)
                    print(f"  trial {trial}: {result['completion_tokens']} tokens; "
                          f"{result['elapsed_sec']}s; {result['end_to_end_tps']} tok/s", flush=True)
            print("Finished", profile, flush=True)
        except Exception as exc:
            print(f"ERROR {profile}: {exc}. Inspect {log_path}", file=sys.stderr, flush=True)
            records.append({"profile": profile, "trial": None, "status": "error", "error": str(exc),
                            "swap_bytes_before": swap_before,
                            "swap_bytes_after": mac_swap_bytes()})
        finally:
            stop_server(proc)
            # Servers and MLX caches may take time to release memory.
            time.sleep(4)
            (out / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["profile", "trial", "status", "elapsed_sec", "completion_tokens", "prompt_tokens",
              "end_to_end_tps", "swap_bytes_before", "swap_bytes_after", "finish_reason", "error"]
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    groups = {}
    for r in records:
        if r.get("status") == "ok" and r.get("end_to_end_tps") is not None:
            groups.setdefault(r["profile"], []).append(r["end_to_end_tps"])
    print("\n===== Summary: end-to-end completion tok/s =====")
    for k, values in groups.items():
        print(f"{k:16} avg {sum(values) / len(values):7.2f} tok/s  n={len(values)}")
    print("Saved:", out.resolve() / "results.csv", flush=True)
    return 0 if len(groups) == len(profiles) else 1


if __name__ == "__main__":
    sys.exit(main())
