#!/bin/bash
# Which --max-context values start on this card: BIN dir, then "CTX [extra args]" configs.
# Env passes through (NINFER_INKLING_KV_Q8=1). Writes /root/gbench/ninfer/fit.txt.
BIN=$1; shift
ART=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
OUT=/root/gbench/ninfer/fit.txt; mkdir -p /root/gbench/ninfer
for cfg in "$@"; do
  set -- $cfg; CTX=$1; shift
  LOG=/root/logs/fit-ninfer-$CTX.log
  $BIN/ninfer-serve $ART --model-id inkling2-mini --max-context $CTX --host 127.0.0.1 --port 8090 "$@" > $LOG 2>&1 &
  PID=$!; ok=DOWN
  for i in $(seq 1 120); do
    if curl -sf localhost:8090/health >/dev/null 2>&1; then ok=UP; break; fi
    kill -0 $PID 2>/dev/null || break; sleep 2
  done
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)
  WHY=$(grep -i -E "error|fail|not enough|out of memory|exceed" $LOG | head -1 | cut -c1-160)
  echo "$(date -u +%H:%M:%S) ctx=$CTX [$*] q8=${NINFER_INKLING_KV_Q8:-0} | $ok | $MEM | $WHY" | tee -a $OUT
  kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 3
done
echo FIT_DONE | tee -a $OUT
