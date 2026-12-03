#!/bin/zsh
# Honest comparison suite (aligned packs, F_NOCACHE really bypassing the page cache, iostat cross-check).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native5.dylib
[ -f pack_qwen3_30b/index.json ] || python3 make_aligned_pack.py cold_model pack_qwen3_30b
( while true; do echo "$(date +%s) $(iostat -d -c 2 -w 1 disk0 | tail -1)"; done ) > review/iostat4.log &
IOPID=$!
run() { # tag model pack ref ntok args...
  tag=$1; m=$2; pk=$3; ref=$4; nt=$5; shift 5
  echo "===== $tag ====="
  LES_PACK=$pk python3 les_engine7.py $m $ref $nt --prompts explain_en,chat_ru "$@" 2>&1 | grep -v -i warn > review/c_$tag.log
  grep -E "budget|native\]|_en:|_ru:|Footprint|rror" review/c_$tag.log
  f=$(ls -t les_results/v7_* | head -1); cp $f review/c_$tag.json
  python3 iostat_cmp.py review/iostat4.log review/c_$tag.json
  python3 tools_mincore.py $pk
}
M30=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model; M122=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
run 30b_naive   $M30  pack_qwen3_30b   les_ref.json 128 --slots 40 --prefetch 0
run 30b_les2    $M30  pack_qwen3_30b   les_ref.json 128 --budget-gb 2
run 30b_les45   $M30  pack_qwen3_30b   les_ref.json 128 --budget-gb 4.5
run 30b_les45_pf0 $M30 pack_qwen3_30b  les_ref.json 128 --budget-gb 4.5 --prefetch 0
run 122b_naive  $M122 pack_qwen35_122b none 128 --slots 40 --prefetch 0
kill $IOPID
echo COMPARE DONE
