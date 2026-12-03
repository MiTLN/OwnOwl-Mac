#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
python3 les_engine4.py run $M les_ref.json 128 --slots 6300 --prefetch 8 --threads 32 --prompts explain_en,explain_en 2>&1 | grep -v -i warn
python3 les_engine4.py run $M les_ref.json 128 --slots 6300 --prefetch 0 --threads 32 --prompts explain_en,explain_en 2>&1 | grep -v -i warn
echo PROF2 DONE
