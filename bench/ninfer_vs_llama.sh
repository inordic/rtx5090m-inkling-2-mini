#!/bin/bash
# Same GGUF (UD-IQ4_XS), F16 KV, one sequence, 3 reps: NInfer-all ninfer_bench vs llama-bench of the patched llama.cpp mix.
# Mirrors the table in ninfer-all docs/inkling2.md (prefill 2048/10000, decode 128, decode after 10000).
set -u
OUT=/root/gbench/ninfer; mkdir -p $OUT
NB=/opt/inkling/engine/ninfer-all/ninfer_bench
ART=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
LC=/opt/inkling/engine/llama.cpp-mix
G=/opt/models/inkling/gguf/Inkling-2-Mini-UD-IQ4_XS.gguf
nvidia-smi --query-gpu=name,power.limit,clocks.max.sm,memory.used --format=csv,noheader > $OUT/gpu.txt
echo "== ninfer_bench ($NB)" | tee $OUT/ninfer.txt
$NB --weights $ART -p 2048,10000 -n 128 -pg 10000,128 -r 3 --warmup 1 --spec none --max-ctx 12288 2>&1 | tee -a $OUT/ninfer.txt
echo "== llama-bench (patched mix)" | tee $OUT/llama.txt
LD_LIBRARY_PATH=$LC $LC/llama-bench -m $G -fa 1 -ngl 99 -t 8 -r 3 -p 2048,10000 -n 128 -o md 2>/dev/null | tee -a $OUT/llama.txt
LD_LIBRARY_PATH=$LC $LC/llama-bench -m $G -fa 1 -ngl 99 -t 8 -r 3 -p 0 -n 128 -d 10000 -o md 2>/dev/null | tee -a $OUT/llama.txt
echo BENCH_DONE | tee -a $OUT/llama.txt
