# Results

All measurements come from one RTX 5090 Laptop GPU (GB203, 24 GB, 896 GB/s, 150–175 W), one request at a time, 20–21 Nov 2026. The weights are Unsloth's GGUFs at revision `ae9327c5`. The raw outputs are in [`raw/`](raw).

## Speed, short context (same UD-IQ4_XS weights)

`ninfer_bench` and `llama-bench`, F16 KV unless stated, 3 repetitions ([`raw/ninfer-bench-stock.txt`](raw/ninfer-bench-stock.txt), [`raw/llama-bench-iq4xs.txt`](raw/llama-bench-iq4xs.txt)).

| Engine | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---:|---:|---:|---:|
| llama.cpp mix + 5 patches | 1,897 | 1,618 | 80.1 | 75.2 |
| NInfer-all 2026-11-21.2 | 3,263 | 2,630 | 122.4 | 108.9 |
| NInfer-all + patch, F16, 128 splits | 3,258 | 2,941 | 121.7 | |
| NInfer-all + patch, 8-bit KV | 3,229 | 2,918 | 121.4 | |
| **NInfer-all + patch, 4-bit KV** | **3,223** | **2,907** | **121.3** | |
| NInfer-all + patch, 4-bit KV, experts in host RAM (1M context) | 3,292 | 2,928 | 113.9 | 104.5 |

NInfer-all's author measured 6,664 / 182 tok/s (prefill 10K / decode) on a 575 W desktop RTX 5090 against llama.cpp's 2,318 / 97.

## Speed, long context

The tensor-core far-key path (`NINFER_INKLING_FAR`), at 64K: `ninfer_bench -pg 65536,64`, 8-bit KV, one run.

| Far keys | Prefill average | Decode after 64K |
|---|---:|---:|
| released scalar kernel | 1,163 | 76.0 |
| tensor cores | **2,515** | 75.8 |
| tensor cores, 128 decode splits, 4-bit KV | **2,645** | **93.9** |

Retrieval runs through the server: one document, three planted "catalog numbers", one question, reasoning effort low ([`raw/needle.jsonl`](raw/needle.jsonl)). Prefill is the average over the whole prompt.

| Engine and setup | Prompt tokens | Answer | Prefill | Decode |
|---|---:|---|---:|---:|
| llama.cpp, Q4_K_XL, f16 KV, 128K | 15K / 60K / 120K | 9/9 | 1,528 / 1,415 / 1,297 | 69 / 60 / 50 |
| llama.cpp, Q4_K_XL, q4_0, 512K | 230K | exact | 986 | 39 |
| llama.cpp, Q4_K_XL, q4_0, 512K | 470K | exact | 704 (11 min) | 26 |
| llama.cpp, IQ3_XXS, q4_0, 1M | 968K | 3/3 exact | 433 (37 min) | 14.5 |
| NInfer-all + 8-bit KV, released attention | 124K | 3/3 | 652 | 58 |
| NInfer-all + 8-bit KV, released attention | 241K | exact | 380 | 40 |
| NInfer-all + 8-bit KV, released attention | 387K | 3/3 | 251 (26 min) | 28 |
| NInfer-all + 8-bit KV + far keys | 124K | exact | 1,749 | 58 |
| NInfer-all + 8-bit KV + far keys | 387K | exact | 1,248 (5.2 min) | 28 |
| NInfer-all + 8-bit KV + far keys + 128 splits | 124K | exact | 1,767 | 77.6 |
| **NInfer-all + 4-bit KV + far keys + 128 splits** | **387K** | **exact** | **1,445 (4.5 min)** | **48.2** |
| same, experts in host RAM, 1M context | 387K | exact | 1,390 | 46.9 |
| same, experts in host RAM, 1M context | 968K | **failed** (thinking drifted into the document) | 798 (20 min) | 23.6 |
| same, experts on the GPU, 736K context | 694K | **failed** (the same) | 956 (12 min) | 32.3 |
| **+ patch 0002 (P out of the F16 subnormal range)**, 736K context | 694K | **exact** | 951 (12 min) | 32.6 |
| **+ patch 0002**, experts in host RAM, 1M context | **968K** | **exact** | **812 (20 min)** | **24.4** |
| **+ patch 0002**, experts in host RAM, 1M context, fact at depth 0.17 | **968K** | **exact** | 810 (20 min) | 24.7 |

Decode at 124K by decode key splits (8-bit KV; one run each): 20 splits (the default on 82 SMs) 58.0, 48 splits 74.3, 96 splits 74.0, 128 splits 77.6.

## Context that fits (24 GB)

NInfer-all with UD-IQ4_XS (startup succeeds; `bench/fit_ninfer.sh`):

| KV | With the DSpark drafter | Without it | Without it, with images (overlay) |
|---|---:|---:|---:|
| F16 (released) | 180K | 213K | |
| 8-bit | 311K | 425K | |
| 4-bit | under 512K | 786K | **736K** |
| 4-bit, experts in host RAM | | **1M** (starts at 19.1 GB; the expert cache shrinks as the KV grows) | 1M |

llama.cpp mix + 5 patches, `-fit off` ([`raw/llama-fit.txt`](raw/llama-fit.txt), the last block is the final build):

| Context | Weights / KV | GPU |
|---|---|---:|
| 256K | Q4_K_XL / q8_0 | 21.6 GB |
| 384K | Q4_K_XL / q8_0 | 23.9 GB |
| 480K | IQ4_XS / q8_0 | 23.8 GB |
| 512K | Q4_K_XL / q4_0 | 22.0–22.4 GB |
| 512K | Q3_K_XL / q8_0 | 22.6 GB |
| 1M | IQ3_XXS / q4_0 | 21.7–22.6 GB |
| 1M | Q3_K_XL / q4_0 | 23.5 GB |

## KV-cache and weight quality

NInfer-all, mean NLL with `ninfer-perplexity --context 32768 --disjoint`, on 131,068 tokens of English fiction, Swedish Wikipedia and code (`bench/make_kld_corpus.py`; [`raw/ninfer-perplexity.txt`](raw/ninfer-perplexity.txt)):

| KV, attention path | Mean NLL | vs F16 |
|---|---:|---:|
| F16, released kernel | 1.445565 | — |
| 8-bit | 1.445946 | +0.026% |
| 4-bit, Hadamard rotation | 1.446308 | +0.051% |
| 4-bit, no rotation | 1.446933 | +0.095% |
| F16, far keys on tensor cores | 1.446106 | +0.037% |
| 8-bit, far keys on tensor cores | 1.445736 | +0.012% |
| 4-bit, far keys on tensor cores | 1.446458 | +0.062% |
| 8-bit, 64K windows, released kernel | 1.433492 | |
| 8-bit, 64K windows, far keys on tensor cores | 1.433201 | −0.020% |

llama.cpp, mean KLD against UD-Q8_K_XL with f16 KV on the same text, 4 × 32K tokens ([`raw/llama-kld-models.txt`](raw/llama-kld-models.txt), [`raw/llama-kld-kv-run1.txt`](raw/llama-kld-kv-run1.txt)). The noise floor (the same model and KV at another batch size) is 0.0087–0.0090:

| Weights + KV | KLD | Same top token |
|---|---:|---:|
| Q4_K_XL + f16 | 0.0090 | 96.6% |
| Q4_K_XL + q8_0 | 0.0089 | 96.6% |
| IQ4_XS + q8_0 | 0.0096 | 96.5% |
| Q4_K_XL + q4_0 | 0.0126 | 95.9% |
| Q4_K_XL + q4_0, no KV rotation | 0.0161 | 95.4% |
| Q3_K_XL + q8_0 | 0.0148 | 95.8% |
| Q3_K_XL + q4_0 | 0.0176 | 95.3% |
| IQ3_XXS + q8_0 | 0.0212 | 94.9% |
| IQ3_XXS + q4_0 | 0.0237 | 94.5% |

## Quality first: weights × KV × window

`ninfer-perplexity --disjoint`, both patches. The 196K window is one window over a slice of the Gutenberg haystack (`bench/make_hay.py`); the 32K windows cover the 131K-token mixed text. [`raw/quality-phase.txt`](raw/quality-phase.txt).

| Weights | KV | 32K windows | 196K window |
|---|---|---:|---:|
| UD-IQ4_XS | F16 | 1.445798 | 2.192467 |
| UD-IQ4_XS | 8-bit | | 2.192344 |
| UD-IQ4_XS | 4-bit (rotated) | 1.446725 | 2.194444 |
| UD-Q4_K_XL | F16 | 1.445335 | |
| **UD-Q4_K_XL** | **8-bit** | **1.445386** | **2.192057** |
| UD-Q4_K_XL | 4-bit (rotated) | | 2.193374 |

Hard retrieval, experts in host RAM, 1M context: four decoys (a revoked old code, and look-alike project names), asked at depths 0.3 and 0.6, plus a two-step alias lookup at depth 0.4. [`raw/hard-retrieval.jsonl`](raw/hard-retrieval.jsonl).

| Setup | ~187K tokens | ~475K tokens | Prefill / decode at ~475K |
|---|---|---|---:|
| **UD-Q4_K_XL, 8-bit KV** | 3/3 | 3/3 | 1,220 / 38.3 |
| UD-IQ4_XS, 4-bit KV | 3/3 | 3/3 | 1,258 / 41.2 |

UD-Q4_K_XL with 8-bit KV and experts in host RAM:
- **Startup:** it starts at 1M with 17.9 GB of KV at most, and a 15.1 GB expert cache holding every expert at first.
- **Short context:** decode 112.0 tok/s, 102.1 after 10K tokens; prefill 2,922 tok/s at 10K.
- **Long documents:** 387K exact (1,371 tok/s prefill, 43.0 decode); 968K exact (779 tok/s, 20.7 min; 19.3 decode).
- **With the experts on the GPU instead:** the larger weights fit less than 327K at 8-bit, and less than 655K at 4-bit.

## Model quality

See [quality.md](quality.md).
