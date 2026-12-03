#!/bin/zsh
# LES engine: reference (resident) once, then runs at several slot budgets (honest: cold copy + F_NOCACHE)
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
SNAP=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*/ | head -1)
[ -f les_ref.json ] || python3 les_engine.py reference $SNAP les_ref.json 128 2>&1 | grep -v -i warn
for S in "$@"; do
  echo "===== slots $S ====="
  python3 les_engine3.py run $M les_ref.json 128 --slots $S --prefetch 8 --prefetch2 ${PF2:-0} --threads 32 2>&1 | grep -v -i warn
done
echo LES3 DONE
