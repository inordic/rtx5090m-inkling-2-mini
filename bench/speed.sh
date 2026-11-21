#!/bin/bash
# speed.sh: llama-bench sweeps on the production build. 1) prefill ubatch sweep at depth 0 / 32K / 128K,
# 2) decode at depth 0 / 32K / 128K / 256K for f16 / q8_0 / q4_0 KV. Results in /root/gbench/speed-*.md
BIN=${BIN:-/opt/inkling/engine/llama.cpp-mix}; export LD_LIBRARY_PATH=$BIN
M=${M:-/opt/models/inkling/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf}
B="$BIN/llama-bench -m $M -ngl 99 -fa 1 -t 8 -r 1 -o md"
$B -p 4096 -n 0 -b 4096 -ub 256,512,1024,2048,4096 -ctk q4_0 -ctv q4_0 -d 0,32768 > /root/gbench/speed-ub.md 2>/root/gbench/speed-ub.err
$B -p 0 -n 128 -ub 2048 -ctk q4_0 -ctv q4_0 -d 0,65536,262144 > /root/gbench/speed-tg-q4_0.md 2>/root/gbench/speed-tg-q4_0.err
$B -p 0 -n 128 -ub 2048 -ctk q8_0 -ctv q8_0 -d 0,65536 > /root/gbench/speed-tg-q8_0.md 2>/root/gbench/speed-tg-q8_0.err
$B -p 0 -n 128 -ub 2048 -ctk f16 -ctv f16 -d 0,65536 > /root/gbench/speed-tg-f16.md 2>/root/gbench/speed-tg-f16.err
echo SPEED_DONE
