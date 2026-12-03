#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
for S in 1200 400; do
  echo "===== v2 slots $S prefetch top-12 ====="
  python3 les_engine2.py run $M les_ref.json 128 --slots $S --prefetch 12 --threads 32 2>&1 | grep -v -i warn
done
echo PF12 DONE
