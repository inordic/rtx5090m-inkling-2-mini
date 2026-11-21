#!/bin/bash
# kld_kv.sh MODEL LABEL CTX CHUNKS TYPES... : KLD of quantized KV caches vs an f16 KV base, same model and binary.
# Uses the patched llama.cpp mix (banded FA on quantized KV). Logs + summary in /root/gbench/kld/.
BIN=${BIN:-/opt/inkling/engine/llama.cpp-mix}
export LD_LIBRARY_PATH=$BIN
M=$1; L=$2; C=$3; N=$4; shift 4
D=/root/gbench/kld; mkdir -p $D
P="$BIN/llama-perplexity -m $M -f /root/bench/kld.txt -c $C --chunks $N -ngl 99 -fa on -t 8"
base=$D/$L-c$C-f16.kld
if [ ! -s $base ]; then
  $P -ctk f16 -ctv f16 --kl-divergence-base $base > $D/$L-c$C-f16.log 2>&1 || { echo "BASE FAILED"; tail -5 $D/$L-c$C-f16.log; exit 1; }
  grep -E "Final estimate" $D/$L-c$C-f16.log | sed "s/^/$L c$C f16 /"
fi
for t in "$@"; do
  env=""; tag=$t
  case $t in *-norot) env="LLAMA_ATTN_ROT_DISABLE=1"; t=${t%-norot};; esac
  case $t in *-copy) env="$env GGML_CUDA_BANDED_QLOAD_DISABLE=1"; t=${t%-copy};; esac
  extra=""
  case $t in *-ub*) extra="-ub ${t##*-ub}"; t=${t%-ub*};; esac   # noise control: same KV type, other ubatch size
  env $env $P $extra -ctk $t -ctv $t --kl-divergence-base $base --kl-divergence > $D/$L-c$C-$tag.log 2>&1 || { echo "$tag FAILED"; tail -5 $D/$L-c$C-$tag.log; continue; }
  echo "$L c$C $tag: $(grep -E "^Mean +KLD|^Same top p|^Mean    PPL\(Q\)|^Maximum KLD|^99.9%  KLD" $D/$L-c$C-$tag.log | tr -s ' ' | tr '\n' '|')"
done
