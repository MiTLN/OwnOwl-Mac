#!/bin/zsh
# Final check of the 16 GiB target: two context profiles, 8 prompts x 256 tokens + a near-max long prompt each.
cd ~/Downloads/LLM_MoE_Project/moe_mac_prototype
./bench122.sh g16_ctx32k --budget-gib 16 --max-ctx 32768 --tokens 256 --long-ctx 30000
./bench122.sh g16_ctx16k --budget-gib 16 --max-ctx 16384 --tokens 256 --long-ctx 15000
echo FINAL16 DONE
