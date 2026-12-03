#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib LES_ATTN_QBLOCK=256
for s in 512 2048; do
  LES_PREFILL_STEP=$s python3 probe_ctx.py cold_qwen35_122b pack_qwen35_122b 2325 4000,16000 16 2>&1 | grep --line-buffered "probe\]"
done
echo "== exactness: step 512 + qblock 256 vs reference (step 512, no blocking) on 16k prompt =="
LES_PREFILL_STEP=512 ./bench122.sh qb256_exact --slots 2325 --max-ctx 32768 --tokens 256 --prompts explain_en --long-ctx 16000 | grep --line-buffered -E "rep0|reference"
echo PROBE2 DONE
