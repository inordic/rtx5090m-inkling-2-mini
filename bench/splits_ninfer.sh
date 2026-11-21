#!/bin/bash
# Decode at ~124K by NINFER_INKLING_DECODE_SPLITS: one server start per value, one needle question each.
BIN=$1; shift
ART=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
OUT=/root/gbench/ninfer/splits.out
cd /root/bench
for S in "$@"; do
  NINFER_INKLING_KV_Q8=1 NINFER_INKLING_DECODE_SPLITS=$S $BIN/ninfer-serve $ART --model-id inkling2-mini --max-context 425984 \
    --spec none --host 127.0.0.1 --port 8090 > /root/logs/ninfer-splits-$S.log 2>&1 &
  PID=$!
  for i in $(seq 1 90); do curl -sf localhost:8090/health >/dev/null && break; sleep 2; done
  AT_MODEL=inkling2-mini python3 needle.py --host 127.0.0.1 --port 8090 --cpt 3.55 --haystack hay.txt --noun "catalog number" \
    --effort low --max-tokens 4096 --out /root/gbench/ninfer/needle.jsonl --label nf-splits$S-128k --lengths 131072 --depths 0.25 \
    | sed "s/^/splits=$S /" >> $OUT
  kill $PID; wait $PID 2>/dev/null; sleep 3
done
echo SPLITS_DONE >> $OUT
