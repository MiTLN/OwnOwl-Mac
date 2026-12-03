#!/bin/zsh
# Test 1b: honest SSD-only run. Cold (uncached) model copy + F_NOCACHE + KV 256 MiB + MLX cache 256 MiB.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
SNAP=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*/ | head -1)
COLD=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
[ -f $COLD/model-00004-of-00004.safetensors ] || python3 -I cold_copy.py $SNAP $COLD
iostat -d -w 1 disk0 > iostat_t1b.txt &
IOP=$!
./memmon.sh mem_C_cold_nocache.txt &
MOE_NOCACHE=1 MOE_MLX_CACHE_LIMIT_MB=256 MOE_TRACE_DIR=$PWD/t1b_trace python3 mac_moe_test.py --model $COLD --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "--kv-cache-memory-bytes 268435456" --out t1b_C_cold_nocache 2>&1 | grep -E 'trial|avg|rror'
wait %2 2>/dev/null
kill $IOP
echo TEST1B DONE
