#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6_t.dylib
for r in 256 512; do
  LES_RESERVE_MIB=$r ./bench122.sh res_$r --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts explain_en,math,json_extract,translate --long-ctx 15000 > /dev/null 2>&1
done
echo MARGIN DONE
