#!/bin/bash
# One server config, one needle question: LABEL L ENVS ARGS... (env assignments as KEY=VAL words before "--")
LABEL=$1; L=$2; shift 2
ENVS=(); while [ "$1" != "--" ]; do ENVS+=("$1"); shift; done; shift
BIN=/opt/inkling/engine/ninfer-all
ART=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
env "${ENVS[@]}" $BIN/ninfer-serve $ART --model-id inkling2-mini --host 127.0.0.1 --port 8090 "$@" > /root/logs/needle-cfg-$LABEL.log 2>&1 &
PID=$!
for i in $(seq 1 120); do curl -sf localhost:8090/health >/dev/null && break; sleep 2; done
cd /root/bench && AT_MODEL=inkling2-mini python3 needle.py --host 127.0.0.1 --port 8090 --cpt 3.55 --haystack hay.txt \
  --noun "catalog number" --effort low --max-tokens 4096 --out /root/gbench/ninfer/needle.jsonl --label $LABEL \
  --lengths $L --depths 0.5 >> /root/gbench/ninfer/needle-cfg.out 2>&1
grep "req#1 done" /root/logs/needle-cfg-$LABEL.log | sed "s/^.*done/$LABEL done/" | cut -c1-260 >> /root/gbench/ninfer/needle-cfg.out
kill $PID; wait $PID 2>/dev/null; sleep 3
