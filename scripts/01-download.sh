#!/bin/bash
# The model files, pinned to the revisions this repo was measured with (20 Nov 2026).
#   NInfer-all serving: UD-Q4_K_XL (1M unit) and UD-IQ4_XS (736K unit) + the vision projector + the DSpark drafter,
#   and the release's tokenizer/config. llama.cpp profiles (optional): UD-Q4_K_XL (512K/256K) and UD-IQ3_XXS (1M).
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
HF=/opt/venv-hf/bin/hf
U=unsloth/Inkling-2-Mini-GGUF;        UREV=ae9327c5fbc7333116ba32eee78bb5d2bbefae4f
T=thinkingmachines/Inkling-2-Mini;     TREV=1fb4134b9a74f9681054f4ef82e4bf1f458a2337
G=/opt/models/inkling/gguf; TM=/opt/models/inkling/tm
mkdir -p $G $TM
$HF download $U --revision $UREV --local-dir $G Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-IQ4_XS.gguf \
  mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0.gguf
$HF download $T --revision $TREV --local-dir $TM config.json tokenizer.json tokenizer_config.json \
  chat_template.jinja generation_config.json special_tokens_map.json processor_config.json
if [ "${LLAMA_PROFILES:-0}" = 1 ]; then
  $HF download $U --revision $UREV --local-dir $G Inkling-2-Mini-UD-IQ3_XXS.gguf
fi
ls -la $G $TM
