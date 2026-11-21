#!/bin/bash
# The NInfer artifact from the GGUFs: weights imported row for row (no requantization), with the vision tower
# and the DSpark drafter. About 2 minutes on 8 cores.
#   WEIGHTS=UD-Q4_K_XL (default; the 1M unit, 18,686,810,112 bytes) or WEIGHTS=UD-IQ4_XS (the 736K unit, 16,790,806,016 bytes)
set -euo pipefail
W=${WEIGHTS:-UD-Q4_K_XL}
SRC=/opt/src/ninfer-all; G=/opt/models/inkling/gguf; TM=/opt/models/inkling/tm; OUT=/opt/models/inkling/ninfer
[ -x /opt/venv-ninfer/bin/python ] || {
  python3 -m venv /opt/venv-ninfer
  /opt/venv-ninfer/bin/pip install -q -U pip
  /opt/venv-ninfer/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  /opt/venv-ninfer/bin/pip install -q numpy safetensors gguf sentencepiece tokenizers
}
mkdir -p $OUT && cd $SRC
/opt/venv-ninfer/bin/python -m tools.convert --model $TM --recipe inkling2_gguf \
  --source gguf=$G/Inkling-2-Mini-$W.gguf --source vision=$G/mmproj-F16.gguf \
  --source dspark=$G/dspark-Inkling-2-Mini-Q8_0.gguf --components text,vision,dspark \
  --name Inkling-2-Mini-$W --out $OUT/Inkling-2-Mini-$W-ninfer-v3.ninfer --device cpu
ls -la $OUT
