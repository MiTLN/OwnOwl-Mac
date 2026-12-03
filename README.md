# OwnOwl Engine - run MoE language models bigger than your RAM on a Mac

An inference engine for Mixture-of-Experts (MoE) language models on Apple Silicon.
The always-needed weights stay in RAM; the experts live on the SSD and are streamed
into a fixed pool of slots on demand, with a router-aware predictor that reads the
next experts ahead of time. Output is **bit-exact** with the normal loader: the
model's own router always decides, prediction only changes what is read early.

It ships with an OpenAI-compatible HTTP server, so it can sit in front of existing
tools in place of the stock model loader.

- Measured on one Mac (details and method in `ENGINE_README.md`):
  Qwen3.5-122B-A10B at an **8 GB** memory budget runs at about **4.9 tokens/s**
  without quality loss. Speed depends mostly on your SSD and memory budget.
- Memory is measured honestly (process footprint, disk bytes, page-cache state),
  not guessed - see `bench.py` and `les_metrics.py`.
- The same engine core powers the iPhone app: https://github.com/MiTLN/OwnOwl-iPhone

## Layout

| Path | What it is |
|---|---|
| `les_core.py`, `les_engine7.py`, `les_engine8.py` | engine core: memory-budgeted loading, streaming MoE layers, expert predictor |
| `native/` | C++ read scheduler (slot pool, per-layer cache, multi-threaded `preadv` straight into MLX buffers); build with `clang++` (see `ENGINE_README.md`) |
| `les_server.py` | OpenAI-compatible server + browser chat (`chat/`) |
| `make_aligned_pack.py` | one-time repack of experts with 16 KiB alignment |
| `bench.py`, `les_metrics.py`, `test_api.py` | reproducible benchmark, macOS memory/disk counters, API tests |
| `les_results/`, `t*_*/`, `mac_moe_*/` | raw experiment results and traces |
| `tools/`, `release/v0.1-baseline/` | trace utilities and the frozen baseline |

Docs: `ENGINE_README.md` (build, run, API, benchmark, results) and
`docs/SSD_OFFLOAD_TEST.md` (baseline SSD-offload test). Scripts were written with
`~/Downloads/LLM_MoE_Project/moe_mac_prototype` as the working folder - adjust
paths to where you put this repository. Model weights are not included.

## License

Free for **non-commercial** use (personal, hobby, research, education, charities)
under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). **Businesses need a
paid license** - see [COMMERCIAL.md](COMMERCIAL.md). This is source-available, not
OSI open source.

(c) 2026 Mihhail (github.com/MiTLN)
