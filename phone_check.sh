#!/bin/zsh
# Bit-exactness vs stock mlx-lm (reference = original block code on the complete expert tensors), phone-sized settings,
# then speed with the measured iPhone 13 Pro limits (app memory 2.99 GiB, flash 1.78 GB/s).
exec </dev/null; cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
export LES_RESERVE_MIB=512 LES_PREFILL_STEP=128 LES_NATIVE_LIB=les_native8.dylib LES_ENGINE=les_engine8
OUT=review/iphone13pro; mkdir -p $OUT
chk() {  # tag model pack
  A=(--max-ctx 2048 --tokens 24 --prompts explain_en,code_py,chat_ru --reference $OUT/refpure_$1.json)
  rm -f $OUT/refpure_$1.json
  LES_REFERENCE=1 LES_EMBED_SSD=0 LES_ATTN_QBLOCK=0 LES_ELASTIC=0 LES_WARMUP=0 python3 bench.py $2 --pack $3 --slots 64 $A --out $OUT/refR_$1.json > $OUT/refR_$1.log 2>&1
  python3 bench.py $2 --pack $3 --budget-gib 2.99 $A --out $OUT/refE_$1.json > $OUT/refE_$1.log 2>&1
  grep -h "identical" $OUT/refE_$1.log | tail -4
}
speed() {  # tag model pack
  python3 - <<PY
import glob, les_metrics as M
M.evict_page_cache(glob.glob("$3/*.bin")+glob.glob("$2/*.safetensors"))
PY
  sleep 20
  LES_IO_MBPS=1780 python3 bench.py $2 --pack $3 --budget-gib 2.99 --max-ctx 2048 --tokens 128 --threads 16 \
     --prompts explain_en,code_py,chat_ru --repeat 2 --out $OUT/ip13_$1.json > $OUT/ip13_$1.log 2>&1
  grep SUMMARY $OUT/ip13_$1.log | cut -c1-300
}
echo "== ling check"; chk ling ling_mini_2_0_4bit pack_ling_mini
echo "== qwen30 check"; chk qwen30 cold_model pack_qwen3_30b
echo "== ling speed"; speed ling ling_mini_2_0_4bit pack_ling_mini
echo "== qwen30 speed"; speed qwen30 cold_model pack_qwen3_30b
echo "[phone] done $(date)"
