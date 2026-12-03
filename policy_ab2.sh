#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6.dylib
P=explain_en,math,json_extract,translate
LES_DECAY=0 LES_KEEP_UNUSED=0 ./bench122.sh pol_base2 --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts $P
LES_DECAY=0.9 LES_KEEP_UNUSED=1 ./bench122.sh pol_f09k2 --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts $P
echo POLICY_AB2 DONE
