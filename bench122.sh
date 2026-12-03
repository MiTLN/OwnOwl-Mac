#!/bin/zsh
# usage: bench122.sh <tag> [extra bench args]
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype && source ~/.venv-vllm-metal/bin/activate
tag=$1; shift
LES_NATIVE_LIB=${LES_NATIVE_LIB:-les_native5.dylib} python3 bench.py cold_qwen35_122b --pack pack_qwen35_122b \
  --reference review/ref122_256.json --out review/b122_$tag.json "$@" 2>&1 | grep --line-buffered -v -i warn | tee review/b122_$tag.log
echo "BENCH $tag DONE"
