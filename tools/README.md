# MoE trace tools for vLLM Metal 0.33.0

Instrumentation **without changing the caching algorithm**: for every expert access it records the layer, expert ids, hits and misses, the bytes returned by `pread`, and the access time. It does not measure real physical NAND reads: the macOS file cache may serve the file operations.

- `moe_trace_v1/` - first version. It expected two blank lines between `self._evict(...)` and `return` inside `ExpertStore.get()`; the installed vLLM Metal differs, so installation stopped without changing the package.
- `moe_trace_v1_1/` - fixed anchor (the only `return` in `ExpertStore.get()`), plus `status` and `check` commands.

## Install (v1.1)

With the `.venv-vllm-metal` environment active:

```bash
python3 tools/moe_trace_v1_1/install_trace.py status
python3 tools/moe_trace_v1_1/install_trace.py check      # dry run, writes nothing
python3 tools/moe_trace_v1_1/install_trace.py install    # backs up moe_offload.py, writes the instrumented version
```

The installer matches known vLLM Metal 0.33.0 strings strictly and saves a backup next to the package file; if the version does not match it stops. The model, LRU and cache size are unchanged.

## Collect and analyze

```bash
mkdir -p mac_moe_trace
MOE_TRACE_DIR="$PWD/mac_moe_trace" python3 mac_moe_test.py \
  --profiles offload:0.4 --gpu-memory-utilization 0.4 \
  --trials 1 --max-tokens 128 --out mac_moe_trace_results
python3 tools/moe_trace_v1_1/analyze_trace.py mac_moe_trace
```

Traces contain **only expert and layer ids**, not prompt text or model weights.

## Restore

```bash
python3 tools/moe_trace_v1_1/install_trace.py restore
```

Do not update vLLM Metal while tracing is installed; run `restore` first.

## Notes

- File reads in eight threads are already implemented in the original vLLM Metal.
- Tracing has overhead; compare tok/s with tracing on and off under the same parameters.
- A 0.4 GiB buffer limits the expert cache, **not the process's whole physical RAM**.
- If the Mac starts swapping heavily, stop the test with Ctrl+C.
