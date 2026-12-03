#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
echo "===== zero-I/O overhead check (all experts fit, same prompt twice) ====="
python3 les_engine5.py $M les_ref.json 128 --slots 6300 --prompts explain_en,explain_en 2>&1 | grep -v -i warn
for S in 200 1200; do
  echo "===== native slots $S ====="
  python3 les_engine5.py $M les_ref.json 128 --slots $S --prefetch 8 --threads 32 2>&1 | grep -v -i warn
done
echo NATIVE DONE
