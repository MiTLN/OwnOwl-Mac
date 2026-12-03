#!/bin/zsh
# Repeated A/B, alternating engine order: R1 ours→tuff, R2 tuff→ours, R3 ours→tuff.
# Before each engine run: both engines' model files are evicted from the page cache, 60 s cool-down,
# 10 s idle system-memory baseline. Same 8 prompts × 256 tokens (+ warmup) per run; long prompt skipped.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
OUT=${OUT:-review/ab3}; MODEL_DIR=${MODEL_DIR:-gpt_oss_120b}; mkdir -p $OUT
TUFF_FILES="$HOME/Library/Application Support/TUFF/Models/gpt-oss-120b.gturbo/**"
TUFF_FLAGS="--expert-cache-slots 16 --prefill on --max-context 16384 --temperature 0 --reasoning medium"

prep() {  # $1 = tag
  python3 - <<EOF
import glob, os, les_metrics as M
fs = [f for g in ["pack_gpt_oss_120b/*.bin", "$MODEL_DIR/*.safetensors", os.path.expanduser("$TUFF_FILES")]
      for f in glob.glob(g, recursive=True) if os.path.isfile(f)]
M.evict_page_cache(fs); print("[ab3] evicted, still cached GB:", round(M.page_cache_resident(fs)[0] / 1e9, 2))
EOF
  sleep 60
  python3 sysmem.py $OUT/base_$1.json
  if [ -n "$MEMHOG" ]; then  # memory-pressure test: simulated busy apps holding $MEMHOG GiB during the run
    python3 memhog.py $MEMHOG > $OUT/memhog_$1.log 2>&1 &
    HOG=$!; sleep 20
  fi
}
unhog() { [ -n "$HOG" ] && kill $HOG 2>/dev/null; HOG=""; }

run_ours() {  # $1 = round
  prep ours_r$1
  LES_NATIVE_LIB=les_native7.dylib python3 les_server.py $MODEL_DIR --pack pack_gpt_oss_120b --budget-gib 16 \
      --max-ctx 16384 --port 8765 --name gpt-oss-120b > $OUT/server_r$1.log 2>&1 &
  SP=$!
  for i in {1..120}; do grep -q "OpenAI API at" $OUT/server_r$1.log && break; sleep 2; done
  python3 compare_engines.py --url http://127.0.0.1:8765 --model gpt-oss-120b --proc les_server.py \
      --model-files "pack_gpt_oss_120b/*.bin;$MODEL_DIR/*.safetensors" --tag ours_r$1 --long-tokens 0 \
      --sys-baseline $OUT/base_ours_r$1.json --out $OUT/ours_r$1.json
  kill $SP; wait $SP 2>/dev/null; unhog; sleep 5
}

run_tuff() {
  prep tuff_r$1
  python3 tuff_cli_bench.py --flags "$TUFF_FLAGS" --long-tokens 0 --sys-baseline $OUT/base_tuff_r$1.json --out $OUT/tuff_r$1.json
  unhog
}

echo "[ab3] start $(date)"
run_ours 1; run_tuff 1
if [ "${ROUNDS:-3}" -ge 2 ]; then run_tuff 2; run_ours 2; fi
if [ "${ROUNDS:-3}" -ge 3 ]; then run_ours 3; run_tuff 3; fi
echo "[ab3] done $(date)"
