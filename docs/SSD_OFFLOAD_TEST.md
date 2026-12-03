# SSD offloading test for MoE on a Mac (M1 Max class)

A baseline experiment that uses the existing SSD offloading of vLLM Metal (not the engine in this repository).

## What it compares

The same model in three configurations:

1. `resident`: weights in normal unified memory (the reference point).
2. `offload:2`: MoE experts on SSD, 2 GiB cache.
3. `offload:4`: MoE experts on SSD, 4 GiB cache.

It measures **response time, completion tokens/second (including prefill), swap, and the answer text**. Prefix caching is disabled so repeated test requests compare fairly. The starting model, Qwen3-30B-A3B-4bit, is about 17.2 GB and fits in 32 GB of Mac memory, so this is a control for the loss caused by offloading and cache size, not a demonstration of running a huge model.

## Setup

Apple Silicon, macOS 15+, and roughly 25-35 GB of free SSD space for weights/cache/logs (`df -h ~`). Close heavy apps and plug in power. Do not use sudo.

```bash
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
```

Alternative install: https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/ . Check with `vllm --help`. Do not run unknown `curl | bash` scripts without reading them.

## Run

```bash
python3 mac_moe_test.py --dry-run
python3 mac_moe_test.py --profiles resident,offload:2,offload:4 --trials 3
```

The first command only prints the parameters. On the first real run vLLM downloads the weights (about 16-18 GB) from Hugging Face. The script starts a local server on `127.0.0.1:18733`, runs the requests, and stops every server it started; it does not open a network port to the outside. If the model fails to load (incompatible vLLM Metal version or too little unified memory), look in `mac_moe_results/*.log`.

More variants:

```bash
python3 mac_moe_test.py --profiles offload:2 --trials 1 --max-tokens 64      # one short test
python3 mac_moe_test.py --profiles offload:2,offload:4,offload:8 --trials 3   # does a bigger cache help?
python3 mac_moe_test.py --model MODEL_ID --profiles offload:2,offload:4       # another MLX safetensors model
```

If the Mac starts swapping heavily, press **Ctrl+C**, then use a smaller cache or model. Do not raise the wired memory limit (`iogpu wired_limit_mb`).

## Output files

- `mac_moe_results/results.csv` - speed, tokens and swap comparison
- `mac_moe_results/results.json` - full results with texts
- `mac_moe_results/experiment.json` - experiment parameters
- `mac_moe_results/resident.log`, `offload_2.log`, `offload_4.log` - server logs

Check logs for private data or access tokens before sharing them.

## References

- vLLM Metal installation: https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/
- MoE offloading: https://docs.vllm.ai/projects/vllm-metal/en/latest/moe_offload/
- Apple research, 2024: https://machinelearning.apple.com/research/efficient-large-language
- llama.cpp disk offloading PoC, 2026: https://github.com/ggml-org/llama.cpp/discussions/23324
