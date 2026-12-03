#!/bin/zsh
# Prefetch-confidence sweep at fixed slots (isolates the effect), 4 diverse prompts x 256 tokens.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
P=explain_en,chat_ru,code_py,math
LES_PF_MINP=0     ./bench122.sh pf_minp0    --slots 2325 --max-ctx 32768 --tokens 256 --prompts $P
LES_PF_MINP=0.02  ./bench122.sh pf_minp002  --slots 2325 --max-ctx 32768 --tokens 256 --prompts $P
LES_PF_MINP=0.04  ./bench122.sh pf_minp004  --slots 2325 --max-ctx 32768 --tokens 256 --prompts $P
LES_PF_MINP=0.08  ./bench122.sh pf_minp008  --slots 2325 --max-ctx 32768 --tokens 256 --prompts $P
LES_PF_MINP=0.04  ./bench122.sh pf_minp004_n10 --slots 2325 --max-ctx 32768 --tokens 256 --prompts $P --prefetch 10
echo SWEEP DONE
