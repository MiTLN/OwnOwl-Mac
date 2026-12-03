#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib
for s in 512 2048; do
  LES_PREFILL_STEP=$s python3 probe_ctx.py cold_qwen35_122b pack_qwen35_122b 2325 4000,16000 16 2>&1 | grep --line-buffered "probe\]"
done
echo PROBE DONE
