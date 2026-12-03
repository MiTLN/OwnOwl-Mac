#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export LES_NATIVE_LIB=les_native3.dylib
for S in 1200 200; do
  echo "===== native v3 (all reads split) slots $S ====="
  python3 les_engine5.py $M les_ref.json 128 --slots $S --prefetch 8 --threads 32 2>&1 | grep -v -i warn
done
echo NATIVE3 DONE
