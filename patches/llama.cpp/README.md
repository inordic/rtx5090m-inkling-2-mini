# llama.cpp patches

These apply on top of Unsloth's Inkling mix rebuilt from git: upstream tag `b12572` plus the 30 pins in [`mix2-prs.txt`](mix2-prs.txt). Those are the 28 PRs of Unsloth's b12572 release manifest in order, with their #385 (chunked relative bias) and #386 (banded flash attention) inserted after #390. [`scripts/11-build-llama-mix.sh`](../../scripts/11-build-llama-mix.sh) does the whole build.

| Patch | What it does |
|---|---|
| `0001-banded-qkv` | Banded flash attention accepts quantized KV (q8_0, q5_1, q5_0, q4_1, q4_0). #386 allowed F16/BF16 only. The scalar kernels get pooled F16 copies |
| `0002-banded-qload` | The banded tensor-core kernel dequantizes q8_0/q4_0 tiles into shared memory while loading them, so there is no F16 copy of the layer's KV. Bit-identical to the copy path (KLD 0.008818 both). `GGML_CUDA_BANDED_QLOAD_DISABLE=1` restores the copy |
| `0003-fattn-qvec` | Standard flash attention on a quantized cache of 32K cells or more uses the vector kernel for 32 rows or fewer, which avoids a runtime F16 copy of the whole cache (about 2 GiB at 512K) on short prompt tails. `GGML_CUDA_FATTN_QVEC_DISABLE=1` turns it off |
| `0004-banded-noreserve` | The CUDA buffer type no longer reserves an F16 K+V copy for every banded node. The 512K compute buffer drops from 6.75 to 4.7 GB |
| `0005-banded-mask-once` | The graph built the n_kv × n_tokens F16 band mask once per layer; now it builds one view per graph. The 256K compute buffer drops from 2,394 to 377 MiB |
