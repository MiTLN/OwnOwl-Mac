#!/bin/zsh
# memmon.sh OUTFILE : samples system memory every 2 s while mac_moe_test.py runs
out=$1; : > $out
sleep 3
while pgrep -f mac_moe_test.py > /dev/null; do
  ts=$(date +%T)
  vm=$(vm_stat | awk '/page size/{ps=$8} /File-backed/{fb=$3} /Anonymous/{an=$3} /wired down/{wi=$4} /occupied by compressor/{co=$5} END{printf "file=%.2fG anon=%.2fG wired=%.2fG compr=%.2fG", fb*ps/2^30, an*ps/2^30, wi*ps/2^30, co*ps/2^30}')
  ec=$(ps -axo rss,command | awk '/[E]ngineCore/{s+=$1} END{printf "%.2fG", s/2^20}')
  echo "$ts $vm engine_rss=$ec" >> $out
  sleep 2
done
