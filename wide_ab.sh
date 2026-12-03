#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6_t.dylib
for w in 6:12 6:16 12:12; do
  LES_PF_WIDE=$w ./bench122.sh wide_${w/:/_} --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts explain_en,math > /dev/null 2>&1
done
./bench122.sh wide_0_8 --budget-gib 16 --max-ctx 16384 --tokens 256 --prompts explain_en,math > /dev/null 2>&1
echo WIDE DONE
