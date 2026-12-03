#!/bin/zsh
# Test 3: honest run + n-gram speculative decoding (lossless with greedy decoding).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
COLD=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export MOE_NOCACHE=1 MOE_MLX_CACHE_LIMIT_MB=256 MOE_READ_THREADS=32
for K in 4 8; do
  echo "== T3 ngram k=$K =="
  SPEC="{\"method\":\"ngram\",\"num_speculative_tokens\":$K,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}"
  python3 mac_moe_test.py --model $COLD --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "--kv-cache-memory-bytes 268435456 --speculative-config '$SPEC'" --out t3_ngram_k$K 2>&1 | grep -E 'trial|avg|rror'
done
echo TEST3 DONE
