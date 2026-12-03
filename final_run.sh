#!/bin/zsh
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
for S in 800 1200; do
  echo "===== v2 slots $S ====="
  python3 les_engine2.py run $M les_ref.json 128 --slots $S --prefetch 8 --threads 32 2>&1 | grep -v -i warn
done
echo "===== I/O ceiling replay (no compute) ====="
python3 -I io_replay.py $M $(ls tp_trace_8/*.jsonl | head -1) 3000
echo FINAL DONE
