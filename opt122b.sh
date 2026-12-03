#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
export LES_NATIVE_LIB=les_native4.dylib
echo "===== A: control (embed in RAM, overhead 1.0 GB) ====="
LES_EMBED_SSD=0 LES_OVERHEAD_GB=1.0 python3 les_engine6.py $M none 128 --budget-gb 8 --prompts explain_en,chat_ru 2>&1 | grep -E "embed\]|budget|native\]|_en:|_ru:|Footprint|rror"
echo "===== B: embed on SSD, overhead 0.6 GB ====="
python3 les_engine6.py $M none 128 --budget-gb 8 --prompts explain_en,chat_ru 2>&1 | grep -E "embed\]|budget|native\]|_en:|_ru:|Footprint|rror"
echo OPT122B DONE
