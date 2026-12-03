#!/bin/zsh
# A/B of the cache retention policy, 16k profile, 4 prompts x 256 tokens (same prompts, same order)
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6.dylib
P=explain_en,math,json_extract,translate
LES_DECAY=0 LES_KEEP_UNUSED=0 ./bench122.sh pol_base --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts $P
LES_DECAY=0.9 LES_KEEP_UNUSED=1 ./bench122.sh pol_f09k --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts $P
echo POLICY_AB DONE
