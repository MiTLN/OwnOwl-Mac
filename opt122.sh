#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
export LES_NATIVE_LIB=les_native4.dylib
for PF in 8 6; do
  echo "===== 122B 8GB, embed on SSD, overhead 0.6, prefetch $PF ====="
  python3 les_engine6.py $M none 128 --budget-gb 8 --prefetch $PF --prompts explain_en,chat_ru --show 2>&1 | grep -v -i warn
done
echo OPT122 DONE
