#!/bin/bash
# The same battery as run_inkling.sh, against a NInfer-all server (strict model id). PORT, LABEL as args.
Q=$(dirname "$0"); cd "$Q"
PORT=${1:-8080}; L=${2:-ninfer}
B=http://127.0.0.1:$PORT; export AT_MODEL=inkling2-mini
QITEMS=items     python3 -I qeval.py --base $B --model inkling2-mini --label $L --samples 3 --out qeval-$L.jsonl > run-$L.log 2>&1
QITEMS=items_sv2 python3 -I qeval.py --base $B --model inkling2-mini --label $L --samples 2 --out sv2-$L.jsonl >> run-$L.log 2>&1
python3 -I agenttest.py --base $B --label $L-high-keep --runs 3 --keep-reasoning --max-tokens 8192 --out agent-$L.jsonl >> run-$L.log 2>&1
echo ALL_DONE >> run-$L.log
