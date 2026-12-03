#!/bin/zsh
# Waits for the Qwen3.5-122B download, makes an uncached copy, runs LES native at RAM budgets.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
while pgrep -f "hf download mlx-community/Qwen3.5-122B" > /dev/null; do sleep 30; done
SNAP=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-122B-A10B-4bit/snapshots/*/ | head -1)
COLD=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_qwen35_122b
[ -f $COLD/config.json ] || python3 -I cold_copy.py $SNAP $COLD
for f in tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json config.json model.safetensors.index.json; do [ -f $SNAP/$f ] && cp -n $SNAP/$f $COLD/ ; done
export LES_NATIVE_LIB=les_native3.dylib
for B in 17 8; do
  echo "===== Qwen3.5-122B-A10B, RAM budget $B GB ====="
  python3 les_engine6.py $COLD none 128 --budget-gb $B --prompts explain_en,chat_ru --show 2>&1 | grep -v -i warn
done
echo RUN122 DONE
