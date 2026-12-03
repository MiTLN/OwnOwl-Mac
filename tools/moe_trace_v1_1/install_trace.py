#!/usr/bin/env python3
"""Reversible, version-checked instrumentation of vllm-metal's MoE ExpertStore (v1.1).

Run using the Python interpreter from the vllm-metal virtual environment.
This does NOT modify the model files or change cache policy.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

SIGNATURE = "# MOE_TRACE_V1_INSTRUMENTATION"
BACKUP_NAME = ".moe_offload.py.moe_trace_v1.backup"
STATE_NAME = ".moe_offload.py.moe_trace_v1.json"


def digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def target_path() -> Path:
    spec = importlib.util.find_spec("vllm_metal")
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError("vllm_metal not found. Activate ~/.venv-vllm-metal/bin/activate")
    target = Path(next(iter(spec.submodule_search_locations))) / "moe_offload.py"
    if not target.is_file():
        raise RuntimeError(f"File not found: {target}")
    return target


def replace_once(s: str, old: str, new: str, tag: str) -> str:
    n = s.count(old)
    if n != 1:
        raise RuntimeError(f"Unexpected moe_offload.py version: {tag}: {n} matches, expected 1. File not modified.")
    return s.replace(old, new, 1)


def patched(source: str) -> str:
    if SIGNATURE in source:
        raise RuntimeError("Instrumentation is already installed")
    source = replace_once(source, "import json\n", "import json\nimport time as _moe_trace_time  " + SIGNATURE + "\n", "import")
    source = replace_once(source,
        "        self.hits = 0\n        self.misses = 0\n",
        """        self.hits = 0
        self.misses = 0
        # Optional low-overhead trace, enabled only when MOE_TRACE_DIR is set.
        self._trace_file = None
        self._trace_lines = 0
        _trace_dir = os.environ.get("MOE_TRACE_DIR")
        if _trace_dir:
            import atexit
            _trace_path = Path(_trace_dir).expanduser()
            _trace_path.mkdir(parents=True, exist_ok=True)
            self._trace_file = open(
                _trace_path / f"moe_trace_{os.getpid()}.jsonl", "a",
                encoding="utf-8", buffering=262144,
            )
            atexit.register(self._trace_file.close)
""", "init")
    source = replace_once(source,
        '        missing = [e for e in experts if (module_path, e) not in self._entries]\n',
        '''        missing = [e for e in experts if (module_path, e) not in self._entries]
        _trace_enabled = self._trace_file is not None
        if _trace_enabled:
            _trace_start_ns = _moe_trace_time.perf_counter_ns()
''', "get start")
    source = replace_once(source,
        '        raws = list(self._pool.map(lambda job: self._read(job[3]), jobs))\n',
        '''        if _trace_enabled:
            _trace_io_start_ns = _moe_trace_time.perf_counter_ns()
        raws = list(self._pool.map(lambda job: self._read(job[3]), jobs))
        if _trace_enabled:
            _trace_io_ns = _moe_trace_time.perf_counter_ns() - _trace_io_start_ns
''', "I/O")
    # Anchor only the unique return statement, not the blank lines around it.
    # vLLM Metal release 0.33.0 omits the extra blank line assumed in v1.
    source = replace_once(source,
        '        return [self._entries[(module_path, expert)] for expert in experts]\n',
        '''        if _trace_enabled:
            _trace_event = {
                "layer": module_path,
                "experts": experts,
                "missing": missing,
                "hits": len(experts) - len(missing),
                "misses": len(missing),
                "requested_read_bytes": sum(len(raw) for raw in raws),
                "read_wall_ms": round(_trace_io_ns / 1e6, 4),
                "get_wall_ms": round(
                    (_moe_trace_time.perf_counter_ns() - _trace_start_ns) / 1e6, 4
                ),
                "cache_bytes_after": self.bytes,
                "ts_ns": _trace_start_ns,
            }
            self._trace_file.write(json.dumps(_trace_event, separators=(",", ":")) + "\\n")
            self._trace_lines += 1
            if self._trace_lines % 128 == 0:
                self._trace_file.flush()

        return [self._entries[(module_path, expert)] for expert in experts]
''', "get end")
    ast.parse(source)
    return source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["install", "restore", "status", "check"])
    args = p.parse_args()
    target = target_path()
    backup = target.with_name(BACKUP_NAME)
    state = target.with_name(STATE_NAME)
    orig = target.read_text(encoding="utf-8")
    print("Target:", target)
    if args.action == "status":
        print("Instrumented:", SIGNATURE in orig)
        print("Backup:", backup.is_file())
        print("State:", state.is_file())
        return
    if args.action == "check":
        changed = patched(orig)
        print("Compatible: change and syntax checks passed.")
        print("SHA256 of original:", digest(orig))
        print("SHA256 of result:", digest(changed))
        print("Nothing written.")
        return
    if args.action == "install":
        if backup.exists() or state.exists():
            raise SystemExit("A backup or state already exists. Use restore first; nothing changed.")
        changed = patched(orig)
        backup.write_text(orig, encoding="utf-8")
        state.write_text(json.dumps({"original_sha256": digest(orig), "patched_sha256": digest(changed)}), encoding="utf-8")
        target.write_text(changed, encoding="utf-8")
        print("Trace installed; original saved to:", backup)
        print("Running with MOE_TRACE_DIR enables recording; without it behavior is unchanged.")
    else:
        if not backup.exists() or not state.exists():
            raise SystemExit("Backup not found; file not modified.")
        meta = json.loads(state.read_text(encoding="utf-8"))
        if digest(orig) != meta["patched_sha256"] or digest(backup.read_text(encoding="utf-8")) != meta["original_sha256"]:
            raise SystemExit("Other changes to this version detected. Automatic restore stopped.")
        target.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
        backup.unlink()
        state.unlink()
        print("Original file restored.")


if __name__ == "__main__":
    main()
