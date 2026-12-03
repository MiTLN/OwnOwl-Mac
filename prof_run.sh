#!/bin/zsh
# Zero-I/O overhead profile: pool holds every expert, same prompt twice (2nd pass fully cached).
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
source ~/.venv-vllm-metal/bin/activate
M=~/Downloads/LLM_MoE_Project/moe_mac_prototype/cold_model
python3 -m cProfile -o prof_zero_io.out les_engine2.py run $M les_ref.json 128 --slots 6300 --prefetch 8 --threads 32 --prompts explain_en,explain_en 2>&1 | grep -v -i warn
python3 -c "import pstats; pstats.Stats('prof_zero_io.out').sort_stats('tottime').print_stats(25)" | tail -40
echo PROF DONE
