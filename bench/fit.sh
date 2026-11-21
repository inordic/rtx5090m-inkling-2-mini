#!/bin/bash
# fit.sh BIN_DIR "QUANT CTX KVTYPE [extra args]" ... : start llama-server with --fit off for each config, report the
# memory breakdown (model / KV / compute) and whether it came up, then stop it. Results appended to /root/gbench/fit.txt.
BIN=$1; shift
for cfg in "$@"; do
  set -- $cfg; q=$1; c=$2; t=$3; shift 3; extra="$*"
  name=fit-$q-$c-$t$(echo "$extra" | tr -d ' -' | cut -c1-20)
  LC_BIN=$BIN/llama-server /root/bench/srv.sh start $name lc -m /opt/models/inkling/gguf/Inkling-2-Mini-UD-$q.gguf \
    -c $c -ctk $t -ctv $t -ngl 99 -fa on --parallel 1 --jinja -t 8 -lv 4 -fit off --host 127.0.0.1 --port 8080 $extra >/dev/null 2>&1
  st=$?; L=/root/bench/logs/$name.log
  mdl=$(grep -oP "CUDA0 model buffer size = +\K[0-9.]+" $L | head -1)
  kv=$(grep -oP "CUDA0 KV buffer size = +\K[0-9.]+" $L | paste -sd+ | bc 2>/dev/null)
  cmp=$(grep -oP "CUDA0 compute buffer size = +\K[0-9.]+" $L | tail -1)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  res=$([ $st -eq 0 ] && echo UP || echo "DOWN: $(grep -i -m1 -E "out of memory|failed to allocate|error" $L | cut -c1-90)")
  line="$(date -u +%T) $q c=$c kv=$t $extra | model ${mdl:-?} kv ${kv:-?} compute ${cmp:-?} MiB | nvidia-smi ${used} MiB | $res"
  echo "$line" | tee -a /root/gbench/fit.txt
  /root/bench/srv.sh stop
done
