#!/bin/zsh
# 8 GB rerun with the native v5 lib: counts bytes actually read (not just queued) to match iostat.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
( while true; do echo "$(date +%s) $(iostat -d -c 2 -w 1 disk0 | tail -1)"; done ) > review/iostat2.log &
IOPID=$!
for b in 8 17; do
  echo "===== actual-read b$b ====="
  python3 les_engine7.py $M none 256 --prompts explain_en,chat_ru --budget-gb $b 2>&1 | grep -v -i warn > review/actual_b$b.log
  cat review/actual_b$b.log
  f=$(ls -t les_results/v7_* | head -1); cp $f review/actual_b$b.json
  python3 iostat_cmp.py review/iostat2.log review/actual_b$b.json
done
kill $IOPID
echo ACTUAL DONE
