#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native4.dylib
echo "===== 30B lossless check after bf16-pool fix (1200 slots) ====="
python3 les_engine6.py ~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model les_ref.json 128 --slots 1200 2>&1 | grep -E "native\]|_en:|_py:|_ru:|rror"
echo "===== 122B 8 GB after fix ====="
LES_PROF=1 python3 les_engine6.py ~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b none 128 --budget-gb 8 --prompts explain_en,chat_ru --show 2>&1 | grep -v -i warn
echo FIX DONE
