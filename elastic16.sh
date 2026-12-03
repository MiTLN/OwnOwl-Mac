#!/bin/zsh
# Elastic pool at the 16 GiB target: same two profiles as final16.sh (+ a short prompt after the long one)
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
export LES_NATIVE_LIB=les_native6.dylib
./bench122.sh el_ctx16k --budget-gib 16 --max-ctx 16384 --tokens 256 --long-ctx 15000
./bench122.sh el_ctx32k --budget-gib 16 --max-ctx 32768 --tokens 256 --long-ctx 30000
echo ELASTIC16 DONE
