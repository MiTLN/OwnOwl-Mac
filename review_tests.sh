#!/bin/zsh
# Tests requested in owner's review: iostat cross-check, 8 vs 17 GB, predictor off, bit-exact verification.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native4.dylib
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
mkdir -p review
( while true; do echo "$(date +%s) $(iostat -d -c 2 -w 1 disk0 | tail -1)"; done ) > review/iostat.log &
IOPID=$!
run() { # tag, extra args
  tag=$1; shift
  echo "===== $tag ====="
  LES_DUMP=review/$tag.dump.json python3 les_engine7.py $M none 256 --prompts explain_en,chat_ru "$@" 2>&1 | grep -v -i warn | tee review/$tag.log
  f=$(ls -t les_results/v7_* | head -1); cp $f review/$tag.json
  python3 iostat_cmp.py review/iostat.log review/$tag.json
}
run b8_pf8  --budget-gb 8
run b17_pf8 --budget-gb 17
run b8_pf0  --budget-gb 8 --prefetch 0
echo "===== verify: 4 layers vs original code+weights ====="
LES_VERIFY=0,15,31,47 python3 les_engine7.py $M none 48 --prompts explain_en,chat_ru --budget-gb 8 2>&1 | grep -E "verify|_en:|_ru:|rror" | tee review/verify.log
kill $IOPID
python3 - <<'P'
import json
d = {t: json.load(open(f"review/{t}.dump.json")) for t in ("b8_pf8", "b17_pf8", "b8_pf0")}
for p in ("explain_en", "chat_ru"):
    a = d["b8_pf8"][p]
    for t in ("b17_pf8", "b8_pf0"):
        b = d[t][p]
        same = a["tokens"] == b["tokens"]
        n = min(len(a["top10"]), len(b["top10"]))
        mx_ = max(abs(x - y) for i in range(n) for x, y in zip(a["top10"][i][1], b["top10"][i][1]))
        ids = all(a["top10"][i][0] == b["top10"][i][0] for i in range(n))
        print(f"{p}: b8_pf8 vs {t}: tokens identical {same} ({len(a['tokens'])}), top-10 ids identical {ids}, max |logit diff| {mx_}")
P
echo REVIEW DONE
