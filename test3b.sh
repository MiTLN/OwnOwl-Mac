#!/bin/zsh
# Test 3b: acceptance rate of lossless n-gram drafts (resident model; vllm-metal forbids spec+offload).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
for K in 4; do
  SPEC="{\"method\":\"ngram\",\"num_speculative_tokens\":$K,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}"
  echo "== resident baseline =="
  python3 mac_moe_test.py --profiles resident --gpu-memory-utilization 0.75 --trials 1 --max-tokens 256 --extra "--kv-cache-memory-bytes 268435456" --out t3b_resident 2>&1 | grep -E 'trial|avg|rror'
  echo "== resident + ngram k=$K =="
  python3 mac_moe_test.py --profiles resident --gpu-memory-utilization 0.75 --trials 1 --max-tokens 256 --extra "--kv-cache-memory-bytes 268435456 --speculative-config '$SPEC'" --out t3b_ngram_k$K 2>&1 | grep -E 'trial|avg|rror'
  grep -iE "acceptance|SpecDecoding|accepted" t3b_ngram_k$K/resident.log | tail -4 | cut -c1-260
done
echo TEST3B DONE
