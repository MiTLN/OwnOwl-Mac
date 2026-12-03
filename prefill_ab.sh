#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
export LES_NATIVE_LIB=les_native4.dylib
for PF in 0 1; do
  echo "== prefill prefetch = $PF =="
  LES_PREFILL_PREFETCH=$PF python3 prefill_test.py $M 4.5 2>&1 | grep -E "^short|^long|Error|error"
done
echo PREFILL AB DONE
