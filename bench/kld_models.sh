#!/bin/bash
# kld_models.sh LABEL CTX CHUNKS "QUANT KV [extra]" ... : KLD of (weight quant, KV type) pairs vs a UD-Q8_K_XL + f16 KV base.
BIN=${BIN:-/opt/inkling/engine/llama.cpp-mix}
export LD_LIBRARY_PATH=$BIN
L=$1; C=$2; N=$3; shift 3
D=/root/gbench/kld; mkdir -p $D
G=/opt/models/inkling/gguf
P="$BIN/llama-perplexity -f /root/bench/kld.txt -c $C --chunks $N -ngl 99 -fa on -t 8 -fit off"
base=$D/$L-c$C-q8kxl-f16.kld
if [ ! -s $base ]; then
  $P -m $G/Inkling-2-Mini-UD-Q8_K_XL.gguf -ctk f16 -ctv f16 --kl-divergence-base $base > $D/$L-c$C-q8kxl-f16.log 2>&1 || { echo "BASE FAILED"; grep -i -E "error|alloc" $D/$L-c$C-q8kxl-f16.log | tail -3; exit 1; }
  echo "$L c$C base Q8_K_XL f16: $(grep -E "Final estimate" $D/$L-c$C-q8kxl-f16.log)"
fi
for cfg in "$@"; do
  set -- $cfg; q=$1; t=$2; shift 2; extra="$*"; tag=$q-$t$(echo "$extra" | tr -d ' -')
  $P -m $G/Inkling-2-Mini-UD-$q.gguf -ctk $t -ctv $t $extra --kl-divergence-base $base --kl-divergence > $D/$L-c$C-$tag.log 2>&1 || { echo "$tag FAILED"; grep -i -E "error|alloc" $D/$L-c$C-$tag.log | tail -3; continue; }
  echo "$L c$C $tag: $(grep -E "^Mean +KLD|^Same top p|^99.0%  KLD" $D/$L-c$C-$tag.log | tr -s ' ' | tr '\n' '|')"
done
