#!/bin/zsh
# Honest re-measurement: experts from the page-aligned pack (no hidden page cache), native v5 actual-read
# counter, iostat cross-check, page-cache residency of the pack before/after, bit-exact verification.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib LES_PACK=pack_qwen35_122b
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
( while true; do echo "$(date +%s) $(iostat -d -c 2 -w 1 disk0 | tail -1)"; done ) > review/iostat3.log &
IOPID=$!
python3 tools_mincore.py pack_qwen35_122b
for spec in "b8_pf8 --budget-gb 8" "b17_pf8 --budget-gb 17" "b8_pf0 --budget-gb 8 --prefetch 0"; do
  tag=${spec%% *}; args=(${=spec#* })
  echo "===== honest $tag ====="
  LES_DUMP=review/h_$tag.dump.json python3 les_engine7.py $M none 256 --prompts explain_en,chat_ru $args 2>&1 | grep -v -i warn > review/h_$tag.log
  cat review/h_$tag.log
  f=$(ls -t les_results/v7_* | head -1); cp $f review/h_$tag.json
  python3 iostat_cmp.py review/iostat3.log review/h_$tag.json
  python3 tools_mincore.py pack_qwen35_122b
done
echo "===== verify (pack) ====="
LES_VERIFY=0,15,31,47 python3 les_engine7.py $M none 32 --prompts explain_en --budget-gb 8 2>&1 | grep -E "verify|pack|rror"
kill $IOPID
python3 - <<'P'
import json
old = json.load(open("review/b8_pf8.dump.json"))
for t in ("b8_pf8", "b17_pf8", "b8_pf0"):
    d = json.load(open(f"review/h_{t}.dump.json"))
    for p in ("explain_en", "chat_ru"):
        a, b = old[p], d[p]; n = min(len(a["top10"]), len(b["top10"]))
        mx_ = max(abs(x - y) for i in range(n) for x, y in zip(a["top10"][i][1], b["top10"][i][1]))
        print(f"{p}: safetensors-b8 vs pack-{t}: tokens identical {a['tokens'] == b['tokens']}, max |logit diff| {mx_}")
P
echo HONEST DONE
