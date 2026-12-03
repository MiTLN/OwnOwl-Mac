#!/bin/zsh
# New retention policy (default) + footprint-checked elastic pool, both 16 GiB profiles
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6.dylib
./bench122.sh pol_ctx16k --budget-gib 16 --max-ctx 16384 --tokens 256 --long-ctx 15000
./bench122.sh pol_ctx32k --budget-gib 16 --max-ctx 32768 --tokens 256 --long-ctx 30000
echo POLICY16 DONE
