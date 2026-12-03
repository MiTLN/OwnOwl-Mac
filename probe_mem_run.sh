#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib LES_ATTN_QBLOCK=256
for n in 512 2048; do python3 probe_prefill_mem.py cold_qwen35_122b pack_qwen35_122b 2325 $n 2>&1 | grep --line-buffered "mem\]"; done
echo MEMPROBE DONE
