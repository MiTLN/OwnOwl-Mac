#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
LES_NATIVE_LIB=les_native5.dylib python3 bench.py cold_model --pack pack_qwen3_30b --budget-gb 4.5 --max-ctx 8192 --tokens 32 --prompts explain_en,chat_ru --long-ctx 2000 --reference review/smoke_ref.json --out review/smoke.json 2>&1 | grep -v -i warn
echo SMOKE DONE
