#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export LES_NATIVE_LIB=les_native3.dylib
for CFG in "8 32" "10 32" "12 32" "8 16" "8 64"; do
  set -- ${=CFG}
  echo "===== v3 slots 1200 prefetch $1 threads $2 ====="
  python3 les_engine5.py $M les_ref.json 128 --slots 1200 --prefetch $1 --threads $2 --prompts explain_en,chat_ru 2>&1 | grep -E "explain_en|chat_ru|Footprint"
done
echo SWEEP DONE
