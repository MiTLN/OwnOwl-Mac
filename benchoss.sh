#!/bin/zsh
# gpt-oss-120b (MXFP4) at the 16 GiB target: two context profiles; the first writes the reference, the second must match it
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
export LES_NATIVE_LIB=les_native7.dylib
run() { tag=$1; shift; python3 bench.py gpt_oss_120b --pack pack_gpt_oss_120b --reference review/refoss_256.json --out review/oss_$tag.json "$@" 2>&1 | grep --line-buffered -v -i warn > review/oss_$tag.log; }
run ctx16k --budget-gib 16 --max-ctx 16384 --tokens 256 --long-ctx 15000
run ctx32k --budget-gib 16 --max-ctx 32768 --tokens 256 --long-ctx 30000
echo BENCHOSS DONE
