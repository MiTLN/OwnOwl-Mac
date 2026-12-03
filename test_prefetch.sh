#!/bin/zsh
# Lookahead prefetch test (honest mode: cold model copy, F_NOCACHE, KV 256 MiB, 32 read threads).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
COLD=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export MOE_NOCACHE=1 MOE_MLX_CACHE_LIMIT_MB=256 MOE_READ_THREADS=32
for N in 8 12; do
  echo "== prefetch top-$N =="
  rm -rf tp_trace_$N
  MOE_PREFETCH_N=$N MOE_TRACE_DIR=$PWD/tp_trace_$N python3 mac_moe_test.py --model $COLD --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "--kv-cache-memory-bytes 268435456" --out tp_prefetch_$N 2>&1 | grep -E 'trial|avg|rror'
  grep -h "lookahead" tp_prefetch_$N/offload_0.4.log | tail -1 | cut -c1-160
done
echo PREFETCH DONE
