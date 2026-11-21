#!/bin/bash
# NInfer-all prefill and decode by depth (one sequence, spec none). BIN dir; env NINFER_INKLING_KV_Q8 passes through.
BIN=$1; shift; TAG=$1; shift
ART=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
OUT=/root/gbench/ninfer/depth-$TAG.txt
for P in "$@"; do
  CTX=$((P + 1024))
  echo "== pg $P,128 q8=${NINFER_INKLING_KV_Q8:-0}" >> $OUT
  $BIN/ninfer_bench --weights $ART -pg $P,128 -r 1 --warmup 0 --spec none --max-ctx $CTX 2>&1 | grep -E "^pp[0-9]+\+tg|prefill t/s|ERROR|error" >> $OUT
done
echo DEPTH_DONE >> $OUT
