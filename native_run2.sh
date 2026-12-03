#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export LES_NATIVE_LIB=les_native2.dylib
for S in 1200 200; do
  echo "===== native v2 (parallel demand reads) slots $S ====="
  python3 les_engine5.py $M les_ref.json 128 --slots $S --prefetch 8 --threads 32 2>&1 | grep -v -i warn
done
echo NATIVE2 DONE
