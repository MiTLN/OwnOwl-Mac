#!/bin/zsh
# iPhone 13 Pro simulation on the Mac: Qwen3-30B-A3B 4-bit, memory budget = app limit, disk bandwidth capped
# to phone flash speed (LES_IO_MBPS in native/les_native8.dylib; unset = identical to les_native7).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
OUT=review/iphone13pro; mkdir -p $OUT
run() {  # tag budget_gib mbps
  python3 - <<PY
import glob, les_metrics as M
fs=glob.glob("pack_qwen3_30b/*.bin")+glob.glob("cold_model/*.safetensors"); M.evict_page_cache(fs)
PY
  sleep 20
  LES_PREFILL_STEP=128 LES_IO_MBPS=$3 LES_NATIVE_LIB=les_native8.dylib python3 bench.py cold_model --pack pack_qwen3_30b \
     --budget-gib $2 --max-ctx 2048 --tokens 128 --threads 16 --prompts explain_en,code_py,chat_ru --repeat 2 --reference review/iphone13pro/ref30b.json --out $OUT/$1.json > $OUT/$1.log 2>&1
  grep "SUMMARY" $OUT/$1.log | cut -c1-400
}
run mac_b3.0_nolimit 3.0 ""
run ip_b3.0_1500     3.0 1500
run ip_b2.5_1500     2.5 1500
run ip_b4.0_1500     4.0 1500
run ip_b3.0_1000     3.0 1000
echo "[sim] done $(date)"
