#!/bin/zsh
# Test 2: honest run + 32 read threads.  Test 3: + n-gram speculative decoding (lossless, greedy).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
COLD=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
BASE="--kv-cache-memory-bytes 268435456"
export MOE_NOCACHE=1 MOE_MLX_CACHE_LIMIT_MB=256 MOE_READ_THREADS=32
echo "== T2 threads32 =="
python3 mac_moe_test.py --model $COLD --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "$BASE" --out t2_threads32 2>&1 | grep -E 'trial|avg|rror'
for K in 4 8; do
  echo "== T3 ngram k=$K =="
  python3 mac_moe_test.py --model $COLD --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "$BASE --speculative-config {\"method\":\"ngram\",\"num_speculative_tokens\":$K,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}" --out t3_ngram_k$K 2>&1 | grep -E 'trial|avg|rror'
done
echo TEST23 DONE
