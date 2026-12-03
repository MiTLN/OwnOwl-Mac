#!/bin/zsh
# Whole-answer comparison: stock mlx-lm blocks on the complete original tensors (reference) vs the engine.
# usage: refcmp.sh <model_dir> <pack> <tag>
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
M=$1; PK=$2; T=$3
export LES_NATIVE_LIB=les_native7.dylib
ARGS=(--max-ctx 16384 --tokens 24 --prompts explain_en,math,json_extract,chat_ru --long-ctx 1200 --dialog --reference review/refpure_$T.json)
rm -f review/refpure_$T.json
LES_REFERENCE=1 LES_EMBED_SSD=0 LES_ATTN_QBLOCK=0 LES_ELASTIC=0 LES_WARMUP=0 python3 bench.py $M --pack $PK --slots 64 $ARGS --out review/refR_$T.json 2>&1 | grep --line-buffered -v -i warn > review/refR_$T.log
python3 bench.py $M --pack $PK --budget-gib 16 $ARGS --out review/refE_$T.json 2>&1 | grep --line-buffered -v -i warn > review/refE_$T.log
LES_EXT_SEQ=0,136,64,96,8,128,32,112,48,16 LES_CHECK=1 python3 bench.py $M --pack $PK --budget-gib 16 $ARGS --out review/refE2_$T.json 2>&1 | grep --line-buffered -v -i warn > review/refE2_$T.log
echo REFCMP $T DONE
