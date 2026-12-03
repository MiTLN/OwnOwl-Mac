# Engine for MoE models larger than RAM on a Mac (working name: LES)

Runs Mixture-of-Experts models that do not fit in RAM. Experts are read from the SSD into a
fixed-size pool of slots; everything else stays in RAM. Quality is lossless: the weights are
byte-for-byte the same, the model's own router always chooses the experts, and prediction only
affects what is read ahead of time. The server is OpenAI-API compatible, so it can be used in
place of the stock model loader.

> Note: the name "LES" is already used by similar work from OpenBMB (vLLM RFC #63666). A product needs a different name.

## Contents

| File | What it is |
|---|---|
| `les_core.py` | core: loading a model within a memory budget, generation, counters |
| `les_engine7.py` | installs streaming MoE layers into an mlx-lm model, expert prediction, bit-exactness check |
| `native/les_native6.cpp` | C++ read scheduler: slot pool (base + elastic extension), per-layer cache, 32 threads, zero-copy reads into MLX buffers |
| `make_aligned_pack.py` | one-time repack of experts with 16 KiB alignment (otherwise macOS puts them in the file cache) |
| `les_server.py` | HTTP server: OpenAI API and browser chat |
| `bench.py` | reproducible benchmark: speed, spread, honest memory, bytes from disk, bit-exactness |
| `les_metrics.py` | macOS kernel counters: footprint, its peak, process disk bytes; `iostat`; file cache |
| `test_api.py` | API self-test |

## One-time setup

```bash
cd <this repository> && source ~/.venv-vllm-metal/bin/activate
clang++ -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk -O3 -std=c++17 -shared -fPIC native/les_native6.cpp -o native/les_native6.dylib
python3 make_aligned_pack.py <mlx_model_dir> <pack_dir>
```

## Running the server

```bash
LES_NATIVE_LIB=les_native6.dylib python3 les_server.py cold_qwen35_122b --pack pack_qwen35_122b --budget-gib 16 --max-ctx 32768 --port 8765 --name qwen3.5-122b-a10b
```

- `--budget-gib` is the ceiling for the process footprint. It covers the resident weights, the expert pool, the KV reserve for `--max-ctx`, and overhead.
- Elastic pool: while a request needs less context, the free part of the reserve is filled with extra expert slots (a separate array, released before a long request). Disable with `LES_ELASTIC=0`.
- `--max-ctx` is the maximum context length. Memory is reserved for it up front; a longer request gets a 400 `context_length_exceeded`.
- Browser chat: http://127.0.0.1:8765/

### API

```bash
curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen3.5-122b-a10b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":200,"stream":true}'
```

```python
from openai import OpenAI
cl = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
print(cl.chat.completions.create(model="qwen3.5-122b-a10b", messages=[{"role": "user", "content": "Hello!"}]).choices[0].message.content)
```

Supported: `stream` (SSE, `stream_options.include_usage`), `max_tokens` / `max_completion_tokens`,
`temperature`, `top_p`, `seed`, `stop`, `chat_template_kwargs.enable_thinking`, `/v1/completions`,
`/v1/models`, `/health`, `/metrics` (current and peak footprint, memory plan, statistics of the last request).
Requests are processed one at a time (up to 16 queued, then 429). If the client drops the connection,
generation stops.

## Benchmark (reproducible)

```bash
LES_NATIVE_LIB=les_native6.dylib python3 bench.py cold_qwen35_122b --pack pack_qwen35_122b --budget-gib 16 --max-ctx 32768 --tokens 256 --long-ctx 16000 --reference review/ref122_256.json
```

JSON report:
- generation, tok/s: mean, min, max, spread over 8 different prompts;
- prefill speed and the share of time spent waiting for the SSD;
- peak footprint from the kernel (`lifetime_max_phys_footprint`, the same number `footprint` and Activity Monitor show);
- bytes from disk by three independent counters: the engine, the kernel (process bytes) and `iostat disk0`;
- how many model files sit in the file cache before and after (should be ~0);
- token match and SHA-256 of logits against a reference run; `--verify-layers 0,15,31,47` additionally
  compares the MoE block outputs bit-for-bit with the original mlx-lm code on the original weights.

## Honest measurement

- macOS honors `F_NOCACHE` only for aligned reads, hence the aligned pack.
- mlx reads the resident weights through the file cache, so after loading and after every request the
  engine evicts the model's file pages from the cache (`msync(MS_INVALIDATE)`).
- Memory means the process footprint, not RSS.

## Results (Qwen3.5-122B-A10B 4-bit, MacBook Pro M1 Max 32 GB, 8 Nov 2026)

| Profile | Peak footprint | Generation, tok/s (8 prompts) | Prefill |
|---|---:|---|---:|
| `--budget-gib 16 --max-ctx 32768` | 15.85 GiB (on a 30k prompt) | 5.59 mean (4.95-6.19) | ~52 tok/s |
| `--budget-gib 16 --max-ctx 16384` | 15.78 GiB (on a 15k prompt) | 5.98 mean (5.07-7.05) | ~53 tok/s |

Answers are bit-identical to the reference; bytes from disk agree across the three counters; model files in cache: 0 GB.
Reports: `review/b122_g16_ctx32k.json`, `review/b122_g16_ctx16k.json`, API test: `review/test_api.log` (16/16).

### With the elastic pool (native6)

| Profile | Slots (short / long context) | Peak footprint | Generation, tok/s (8 prompts) |
|---|---:|---:|---|
| `--budget-gib 16 --max-ctx 16384` | 2456 / 2200 | 15.81 GiB | 6.13 mean (5.40-6.77) |
| `--budget-gib 16 --max-ctx 32768` | 2445 / 2061 | 15.87 GiB | 5.91 mean (5.23-6.71) |

Answers are bit-identical to the reference. Reports: `review/b122_el_ctx16k.json`, `review/b122_el_ctx32k.json`.

### With the new expert-retention policy (default: `LES_DECAY=0.9`, `LES_KEEP_UNUSED=1`)

| Profile | Peak footprint | Generation, tok/s (8 prompts) |
|---|---:|---|
| `--budget-gib 16 --max-ctx 16384` | 15.80 GiB | **6.24** mean (5.62-7.24) |
| `--budget-gib 16 --max-ctx 32768` | 15.85 GiB | **6.20** mean (5.32-7.60) |

Answers are bit-identical to the reference. Reports: `review/b122_pol_ctx16k.json`, `review/b122_pol_ctx32k.json`.

## Accuracy: what was checked and how (9 Nov 2026)

- **Reference**: `LES_REFERENCE=1` - the original mlx-lm block on the full layer tensors from the checkpoint, standard embedding and attention, the same generation loop. Script `refcmp.sh <model> <pack> <label>`: the reference, the 16 GiB engine, and the engine with a pool rebuild before every request; tokens and logit SHA-256 are compared on identical input tokens (stored in the reference file).
- **Result**: gpt-oss-120b and Qwen3.5-122B - 9/9 full answers bit-identical (short, long ~1.3k tokens, a repeat after it, a 3-turn dialogue) in both modes.
- **MLX detail**: `gather_qmm` picks its kernel from the ratio of rows to experts in the array, and the slot pool has a different size than the original. The engine reproduces the original's choice (`LES_EXACT_SORTED=1`, default).
- **Prefix cache** is on by default; `"cache_prompt": false` in a request recomputes from scratch (diagnostics).
- Long-running checks: `soak_api.py` (mixed load, memory, determinism), `cancel_race.py` (cancel followed immediately by another request), debug `LES_CHECK=1` (slot bytes vs disk), `LES_EXT_RAND=1` (random pool size), `LES_VERIFY=<layers>` (MoE block outputs vs the original).

### gpt-oss-120b (MXFP4), 16 GiB, context up to 16k
```bash
LES_NATIVE_LIB=les_native7.dylib python3 les_server.py gpt_oss_120b --pack pack_gpt_oss_120b --budget-gib 16 --max-ctx 16384 --name gpt-oss-120b
```
Peak 15.59 GiB; generation 8.3-8.8 tok/s on short context, 5.6-6.4 on long (preliminary; speed optimization paused until accuracy is proven). Prefetch = 4 experts (the number of experts the model uses per token).
