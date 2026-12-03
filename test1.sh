#!/bin/zsh
# Test 1: honest RAM budget. A = KV 256MiB + MLX cache 256MiB; B = A + F_NOCACHE (no hidden file cache)
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
KV="--kv-cache-memory-bytes 268435456"
run() { name=$1; shift
  echo "== $name =="
  ./memmon.sh mem_$name.txt &
  env "$@" python3 mac_moe_test.py --profiles offload:0.4 --gpu-memory-utilization 0.4 --trials 1 --max-tokens 128 --extra "$KV" --out t1_$name 2>&1 | grep -E 'trial|avg|rror'
  wait
  sort -t= -k4 mem_$name.txt | tail -1 | sed 's/^/  peak wired sample: /'
}
mkdir -p t1_trace
run A_kv256 MOE_MLX_CACHE_LIMIT_MB=256
run B_kv256_nocache MOE_MLX_CACHE_LIMIT_MB=256 MOE_NOCACHE=1 MOE_TRACE_DIR=$PWD/t1_trace
echo TEST1 DONE
