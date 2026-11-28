# Inkling 2 Mini on an RTX 5090 Laptop GPU (24 GB)

How to serve Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) fast and with a very long context on one **24 GB Blackwell GPU**.

All measurements on an RTX 5090 Laptop GPU: mobile GB203, 24 GB GDDR7, 896 GB/s, 175 W cap, one request at a time. The model is a looped 26B MoE (3.4B active, 5.4B with its three passes), 1M-token native context, image input. Other 24 GB `sm_120` cards should behave alike, untested.

**Quick start:** [RECIPE.md](RECIPE.md) builds everything from an empty LXC container to a served model in about an hour. This page is the overview: what we run, how fast it is, what we found, and where the raw data lives.

---

## What we run

| | |
|---|---|
| Engine | [NInfer-all](https://github.com/iamwavecut/ninfer-all) at pinned release `2026-11-21.2` + [our two patches](patches/ninfer-all) |
| Weights | Unsloth's `UD-Q4_K_XL` GGUF, converted without requantizing |
| KV cache | 8-bit (q8_0) — costs nothing measurable, even at 196K windows |
| Context | 1M tokens, experts in pinned host RAM (elastic GPU cache) |
| Vision | on (tower in host RAM, borrows 156 MiB of GPU while encoding) |
| API | OpenAI-compatible on `:8080`, model id `inkling2-mini` |

**Faster alternative:** `UD-IQ4_XS` weights with a 4-bit KV cache — 2–7% faster, 736K context instead of 1M (see [Quality](#quality)).

**Uncensored variant:** the same recipe works with `nokeepai/Inkling-2-Mini-Unbound-v3-Q4_K_M` on NInfer-all 2026-11-27.5 with DSpark on — measured results in [results/2026-11-28-bitworks-unbound-v3.md](results/2026-11-28-bitworks-unbound-v3.md).

---

## Performance

Same GPU, one request. Raw data in [`results/`](results/).

| | llama.cpp: Unsloth build + our 5 patches | NInfer-all 2026-11-21.2 as released | **This repo: NInfer-all + patches** | NInfer-all 2026-11-27.5 + DSpark (Unbound v3, 2026-11-28) |
|---|---:|---:|---:|---:|
| Context that fits | 512K (Q4_K_XL); 1M with 3-bit weights | ~210K (F16 KV only) | **736K with images; 1M with experts in RAM** | 786K with images |
| Prefill, 2K / 10K prompt | 1,897 / 1,618 tok/s | 3,263 / 2,630 | **3,223 / 2,907** | 3,849 / 10,580 |
| Decode, short chat | 80 tok/s | 122 | **121** | 112 (165 peak with DSpark) |
| Prefill, ~124K prompt | 1,297 (120K, f16 KV) | 652 | **1,767** | 3,567 (120K) |
| Prefill, ~387K prompt | 704 (470K) | does not fit | **1,445 (4.5 min)** | not measured |
| Prefill, ~968K prompt | 433 (37 min, 3-bit) | does not fit | **812 (20 min)** | not measured |
| Decode deep in context | 39 @230K, 26 @470K, 14.5 @968K | 58 @124K | **78 @124K, 48 @387K, 24 @968K** | 74.8 @120K |
| KV-cache quality cost (mean NLL) | q4_0: KLD +0.0036 | none (F16) | **+0.05% (4-bit), +0.03% (8-bit)** | q8_0 (same as 8-bit column) |

Notes on the table: the third column is the faster IQ4_XS/4-bit setup; the served Q4_K_XL/8-bit setup is compared against it under [Quality](#quality). The 2K/10K rows use the same IQ4_XS weights in the first three columns. Long-prompt rows are retrieval runs; every answer was exact. The released NInfer-all can't hold long contexts, so its long-prompt numbers come from our 8-bit KV build with the released attention kernels. Unsloth's released builds run out of memory between 64K and 128K. The fourth column is the Unbound-v3 Q4_K_M weights on NInfer-all 2026-11-27.5 with DSpark on and q8_0 KV, measured 2026-11-28 on the same GPU ([results/2026-11-28-bitworks-unbound-v3.md](results/2026-11-28-bitworks-unbound-v3.md)). Raw data for all columns is in [`results/`](results/).

**Unbound v3 on a newer engine (2026-11-28):** NInfer-all 2026-11-27.5 + DSpark on, Q4_K_M weights, 786K context: prefill 3,849 / 10,580 / 3,567 tok/s at 2K / 10K / 120K prompts, decode 110–112 tok/s (165 peak), 74.8 tok/s at 120K. See [results/2026-11-28-bitworks-unbound-v3.md](results/2026-11-28-bitworks-unbound-v3.md).

---

## Quality

Served setup (Q4_K_XL, 8-bit KV) vs the faster alternative (IQ4_XS, 4-bit KV), both NInfer-all with experts in host RAM and 1M context. Loss is mean NLL from `ninfer-perplexity`; "hard retrieval" = four look-alike decoys plus two-step lookups at 184K–190K and 471K–477K tokens.

| | **UD-Q4_K_XL, 8-bit KV (served)** | UD-IQ4_XS, 4-bit KV (faster) |
|---|---:|---:|
| Loss, 196K window (novel text) | **2.19206** | 2.19444 (+0.11%) |
| Loss, 32K windows (fiction, Swedish, code) | **1.44539** | 1.44673 (+0.09%) |
| Hard retrieval, 200K and 500K | **6/6** | 6/6 |
| Plain retrieval at 387K / 968K | exact / exact | exact / exact |
| Decode, short chat / after 10K | 112 / 102 tok/s | 115 / 104 |
| Prefill 10K / ~477K / ~968K | 2,922 / 1,220 / 779 tok/s | 2,904 / 1,258 / 812 |
| Decode at ~477K / ~968K | 38 / 19 tok/s | 41 / 24 |

- The 4-bit cache's cost grows with window size (+0.05% at 32K, +0.09% at 196K); the 8-bit cache stays at rounding level (−0.006% at 196K).
- Q4_K_XL edges out IQ4_XS on weights alone (1.44534 vs 1.44580 at 32K, F16 cache; KLD vs Q8_K_XL: 0.0090 vs 0.0096 — both at the noise floor).
- The served setup costs 2–4% on short chats and long prompts, and 7–21% decoding deep in long context (larger cache, less room for the GPU expert cache).

---

## Models

Pinned to the revisions we measured: [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) at `ae9327c5`, [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) at `1fb4134b`. (Unsloth squashed history on 21 Nov; the files are identical at `ae9327c5`. The repo has since moved to `8078d149` with a UD-Q4_K_M variant and `Mainline_Support/`.)

**Serving (NInfer-all):**

| File | Bytes | Role |
|---|---:|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,629,759,456 | **The weights we serve** (1M unit). Experts NVFP4 in 20/24 layers, K-quants elsewhere. KLD 0.0090 vs UD-Q8_K_XL |
| `Inkling-2-Mini-UD-IQ4_XS.gguf` | 15,733,755,232 | Faster alternative (736K unit). KLD 0.0096 |
| `mmproj-F16.gguf` | 639,348,160 | Vision tower |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 402,278,560 | DSpark drafter, carried in the artifact but off (`--spec none`) — see finding 7 |
| `config.json`, tokenizer, chat template, generation config | | From the Thinking Machines release |
| `Inkling-2-Mini-UD-Q4_K_XL-ninfer-v3.ninfer` | 18,686,810,112 | Converted here by [`scripts/03-convert.sh`](scripts/03-convert.sh), no requantizing; loaded by the 1M unit |
| `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` | 16,790,806,016 | Same from IQ4_XS for the 736K unit |

**llama.cpp profiles and quality reference:** UD-Q4_K_XL (also 256K/512K profiles), UD-IQ3_XXS 11,663,309,504 B (1M profile, KLD 0.0237 with q4_0 KV), UD-Q3_K_XL 13,631,778,016 B (measured only), UD-Q8_K_XL 22,867,451,616 B (KLD reference).

NInfer-all's author publishes a conversion of the same GGUF at [`WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3`](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3) (rev `50d6ad6`, 16,494,910,976 B — re-uploaded 21 Nov with a Q8_0 vision tower). We measured only our own conversion.

Thinking Machines' native release (NVFP4 + MXFP8 safetensors, 19.5 GB + 0.6 GB MTP head) is what vLLM and SGLang load; it doesn't fit a useful context in 24 GB, so we didn't serve it.

---

## What we found

1. **Engine landscape (as of 2026-11-22).** At measurement time only llama.cpp forks and NInfer-all ran Inkling 2 Mini in 24 GB. vLLM ([#69028](https://github.com/vllm-project/vllm/pull/69028)) and SGLang ([#51926](https://github.com/sgl-project/sglang/pull/51926)) support was unmerged; **both PRs have since merged** (vLLM 2026-11-21, SGLang 2026-11-26) — they load the native 19.5 GB checkpoint and still don't fit a useful context in 24 GB. SGLang's verified 32 GB RTX 5090 recipe capped context at 64K.
2. **llama.cpp: the relative-position bias is the memory trap.** Unsloth's release builds materialise a dense bias over the whole cache — 26 GB at 262K. Unsloth's PRs #385/#386 fix most of it; [our five patches](patches/llama.cpp) do the rest (banded flash attention on quantized KV with in-kernel dequantization, band mask built once per graph). At 256K the compute buffer drops from 2,394 to 377 MiB → **512K** with Q4_K_XL/q4_0, **1M** with IQ3_XXS/q4_0; all planted facts exact at 968K. Details: [research/2026-11-20-llama-cpp-night.md](research/2026-11-20-llama-cpp-night.md).
3. **NInfer-all is 1.5–1.7× faster than that llama.cpp up to ~200K.** Its KV cache is F16 and its prompt attention is a scalar kernel whose cost grows with the square of context: a 387K prompt (8-bit KV) averaged 251 tok/s and took 26 min.
4. **4- and 8-bit KV for the 8 global visits** (`NINFER_INKLING_KV_Q4=1` / `_Q8=1`). q8_0/q4_0 blocks written in the K/V kernel, dequantized into the attention tile: 17 KiB vs 9 KiB per token (vs 32 F16). 4-bit rotates K/V/Q with a 128-point Walsh-Hadamard transform (no RoPE, so q·k is unchanged). Mean NLL over 131K tokens vs F16: **+0.026% (8-bit), +0.051% (4-bit), +0.095% (4-bit without rotation)**.
5. **Far keys on tensor cores.** In a prompt chunk, keys more than 1,024 positions back are past the relative-bias table — plain q·k, all visible. Those go through an m16n8k16 FlashAttention-style kernel (F16 in, FP32 accumulate); nearby keys stay in the original kernel; NInfer's split-combine merges both. Long prompts **5× faster** (387K: 251 → 1,248 tok/s), NLL within rounding. **Trap found:** F16 underflow in P — weights below ~2⁻¹⁴ of the row max become subnormal/zero in P·V while the FP32 row sum still counts them; at 694K the thinking drifted into the document. Patch 0002 computes P as `exp2(s − m + 15)`; after it, 694K and 968K answer exactly.
6. **More decode splits.** The executor split a decode step into 20 key ranges on this 82-SM card, idling most of it at long context. `NINFER_INKLING_DECODE_SPLITS=128`: decode at 124K goes 58 → 78 tok/s, at 387K 28 → 48, no cost at short context.
7. **The DSpark drafter doesn't pay on the pinned release.** In llama.cpp it loses at every depth (52–68 vs 71–73 tok/s); in NInfer-all 2026-11-21.2 it gains little at temperature 1.0, and its F16 cache costs ~4 KiB/token (the difference between 425K and 311K at 8-bit KV). We serve `--spec none`. **Update (2026-11-28):** on NInfer-all 2026-11-27.5 with `--spec dspark` we measure 25–30% draft acceptance and a 165 tok/s short-chat peak vs 112 without — see the [Unbound v3 results](results/2026-11-28-bitworks-unbound-v3.md).
8. **1M on NInfer-all.** With 4-bit KV and `--expert-residency host`, experts live in pinned host memory with an elastic GPU cache: all on GPU at short context, shrinking as KV grows (short-chat decode 122 → 114 tok/s). A 968K prompt reads at 812 tok/s (20 min vs llama.cpp's 37 min with 3-bit weights), decodes at 24.4 tok/s, planted facts exact at depths 0.5 and 0.17.

---

## The model, briefly

- **Agent/coding work:** fast and strong; on Thinking Machines' benchmarks about level with Qwen3.8-27B, far ahead of Gemma 4 31B.
- **Our test set vs Muse Glimmer 30B** ([results/quality.md](results/quality.md)): matches on maths, logic, facts, code and Swedish grammar (128/129 auto-graded); says "I don't know" about made-up subjects 8/9 times; loses a blind Swedish writing comparison 3–9 (correct but translated-sounding).
- **It thinks long and sometimes loops.** `--reasoning-loop conclude` stops a looping reply after ~2,560 thinking tokens with no answer; Inkling can't be made to close thinking early. On other engines, cap `max_tokens`.
- **It reads some planted secrets as credentials.** Asked to retrieve an "access code" from a long document it sometimes refused; our retrieval tests plant "catalog numbers" instead.

---

## Repository layout

| Path | What it is |
|---|---|
| [RECIPE.md](RECIPE.md) | Full build: empty container → served model (~1 h) |
| [patches/ninfer-all/](patches/ninfer-all) | 4/8-bit KV, tensor-core far keys, decode splits, P-range fix (two commits, `git am`) |
| [patches/llama.cpp/](patches/llama.cpp) | Pinned PR list for Unsloth's mix + our five banded-attention patches |
| [patches/ninfer-webui/](patches/ninfer-webui) | Image capability and metrics compatibility for a NInfer web panel |
| [scripts/](scripts) | System setup, download, build, convert, serve |
| [config/systemd/](config/systemd) | Serving units: NInfer-all 736K, NInfer-all 1M (experts in RAM), llama.cpp 256K / 512K / 1M |
| [bench/](bench) | Speed, fit, KLD, retrieval, image and quality tests |
| [results/](results) | Measurements behind every number, raw outputs in `results/raw/` |
| [research/](research) | Engine survey, architecture and long-context notes, working reports |
| [CHANGELOG.md](CHANGELOG.md) | Dated entries, newest first |

---

## Caveats

- **One card, one request.** Numbers come from a 175 W mobile GB203. Desktop cards have more bandwidth and power; NInfer-all's author measured a desktop RTX 5090 at 182 tok/s decode.
- **Retrieval is single-fact.** Long-context tests plant three facts and ask for one. Inkling's own MRCR (near-duplicates at 256K–512K) is 46% — don't expect perfect recall at length.
- **Prefix reuse differs between engines.** NInfer-all resumes at turn boundaries; a new question appended to the same long user message is re-read from the start. llama.cpp reuses it.
- **The patches are ours,** not upstream's. Each new path can be switched off with an environment variable (`NINFER_INKLING_FAR=0`, `NINFER_INKLING_KV_ROT=0`, or no `NINFER_INKLING_KV_*`), which gives released behaviour.

---

## Credits

- [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — Inkling 2 Mini and its DSpark drafter
- [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) — GGUFs and llama.cpp support incl. PRs #385/#386
- [NInfer-all](https://github.com/iamwavecut/ninfer-all) by iamwavecut
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and contributors
- Project Gutenberg (long-context haystack), Wikipedia (Swedish evaluation text)
