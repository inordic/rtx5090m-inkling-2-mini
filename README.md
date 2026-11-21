# Inkling 2 Mini on an RTX 5090 Laptop GPU (24 GB)

How to serve Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) fast and with a very long context on one **24 GB Blackwell GPU**. We measured everything on an RTX 5090 Laptop GPU: the mobile GB203 chip with 24 GB GDDR7, 896 GB/s and a 175 W cap. The model is a looped 26B MoE with 3.4B active parameters (5.4B with its three passes), a 1M-token native context and image input. Other 24 GB `sm_120` cards should behave alike, but we haven't tested any.

The serving setup is [NInfer-all](https://github.com/iamwavecut/ninfer-all) with [two patches from this repo](patches/ninfer-all), and Unsloth's GGUF weights imported without requantizing.
- **What we run:** UD-Q4_K_XL weights with an 8-bit KV cache, a 1M-token context with the experts in host RAM, and images on. This is the quality-first setup: the weights are as good as 8-bit (KLD 0.0090) and the 8-bit cache costs nothing measurable, even at 196K windows.
- **Faster alternative:** UD-IQ4_XS weights with a 4-bit cache, 2–7% faster.

[RECIPE.md](RECIPE.md) is the full setup.

| Same GPU, one request | llama.cpp: Unsloth's Inkling build + our 5 patches | NInfer-all 2026-11-21.2 as released | **This repo: NInfer-all + patches** |
|---|---:|---:|---:|
| Context that fits | 512K (Q4_K_XL); 1M with 3-bit weights | ~210K (F16 KV only) | **736K with images; 1M with experts in RAM** |
| Prefill, 2K / 10K-token prompt | 1,897 / 1,618 tok/s | 3,263 / 2,630 | **3,223 / 2,907** |
| Decode, short chat | 80 tok/s | 122 | **121** |
| Prefill, ~124K-token prompt (average) | 1,297 (120K, f16 KV) | 652 | **1,767** |
| Prefill, ~387K-token prompt (average) | 704 (470K) | does not fit | **1,445 (4.5 min)** |
| Prefill, ~968K-token prompt (average) | 433 (37 min, 3-bit weights) | does not fit | **812 (20 min)** |
| Decode deep in the context | 39 at 230K, 26 at 470K, 14.5 at 968K | 58 at 124K | **78 at 124K, 48 at 387K, 24 at 968K** |
| KV-cache quality cost (mean NLL) | q4_0: KLD +0.0036 | none (F16) | **+0.05% (4-bit), +0.03% (8-bit)** |

The right-hand column is the faster IQ4_XS setup with a 4-bit cache; the setup we serve is compared with it [below](#quality-first-what-we-serve). The llama.cpp column is the best llama.cpp we built. Unsloth's released builds run out of memory between 64K and 128K. The rows at 2K/10K use the same IQ4_XS weights in every column. The long-prompt rows are retrieval runs, and every answer was exact. The released NInfer-all can't hold a long context, so its long-prompt numbers come from our 8-bit KV build before the other two changes; the attention kernels were the released ones. The raw data is in [`results/`](results/).

## Quality first: what we serve

Both NInfer-all setups, with the experts in host RAM and a 1M context. Loss is mean NLL from `ninfer-perplexity`. "Hard retrieval" means four look-alike decoys (a revoked old code, and codes for near-identical project names) and two-step lookups (a note names an alias, and another note far away holds the alias's code), at 184K–190K and 471K–477K tokens.

| | **UD-Q4_K_XL, 8-bit KV (served)** | UD-IQ4_XS, 4-bit KV (faster) |
|---|---:|---:|
| Loss, 196K-token window (novel text) | **2.19206** | 2.19444 (+0.11%) |
| Loss, 32K windows (fiction, Swedish, code) | **1.44539** | 1.44673 (+0.09%) |
| Hard retrieval, 200K and 500K | **6/6** | 6/6 |
| Plain retrieval at 387K / 968K | exact / exact | exact / exact |
| Decode, short chat / after 10K | 112 / 102 tok/s | 115 / 104 |
| Prefill 10K / ~477K / ~968K | 2,922 / 1,220 / 779 tok/s | 2,904 / 1,258 / 812 |
| Decode at ~477K / ~968K | 38 / 19 tok/s | 41 / 24 |

- **Where the quality comes from.** The 4-bit cache's cost grows with the window: +0.05% at 32K and +0.09% at 196K. The 8-bit cache stays at rounding level (−0.006% at 196K).
- **The weights.** Q4_K_XL edges out IQ4_XS: 1.44534 against 1.44580 at 32K with an F16 cache. That matches llama.cpp's KLD against Q8_K_XL: 0.0090, at the noise floor, against 0.0096.
- **What it costs.** The served setup is 2–4% slower on short chats and long prompts, and 7–21% slower decoding deep in a long context, where its larger cache leaves less room for the GPU's expert cache.

## Models

Everything comes from two Hugging Face repositories, pinned to the revisions we measured: [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) at `ae9327c5`, and [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) at `1fb4134b`.

**Serving (NInfer-all):**

| File | Bytes | Role |
|---|---:|---|
| **`Inkling-2-Mini-UD-Q4_K_XL.gguf`** (Unsloth) | 17,629,759,456 | **The weights we serve** (1M unit). Experts are Thinking Machines' own NVFP4 in 20 of 24 layers; the other 4 layers and the attention are K-quants. KLD 0.0090 against UD-Q8_K_XL, at the noise floor |
| `Inkling-2-Mini-UD-IQ4_XS.gguf` (Unsloth) | 15,733,755,232 | The faster alternative (736K unit). Experts NVFP4 in 20 of 24 layers, and Q5_K/Q4_K/IQ4_XS gate-up with Q5_0/IQ4_NL down in the other 4. Attention is Q8_0 (Q6_K/Q5_K in 7 layers), embeddings Q8_0, head Q6_K. KLD 0.0096 |
| `mmproj-F16.gguf` (Unsloth) | 639,348,160 | The vision tower, for image input |
| `dspark-Inkling-2-Mini-Q8_0.gguf` (Unsloth) | 402,278,560 | The DSpark block drafter. It is carried in the artifact but switched off (`--spec none`), see below |
| `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json` (Thinking Machines) | | The tokenizer, chat template (reasoning effort, tool calls) and config the converter reads |
| **`Inkling-2-Mini-UD-Q4_K_XL-ninfer-v3.ninfer`** (built here) | 18,686,810,112 | The weights, vision tower and drafter in NInfer's format, made by [`scripts/03-convert.sh`](scripts/03-convert.sh) without requantizing. This is the file the 1M unit loads |
| `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` (built here) | 16,790,806,016 | The same from IQ4_XS, for the 736K unit (`WEIGHTS=UD-IQ4_XS scripts/03-convert.sh`) |

NInfer-all's author publishes a conversion of the same GGUF, [`WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3`](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3). At revision `50d6ad6` it is 16,494,910,976 bytes, because it was re-uploaded on 21 Nov with a Q8_0 vision tower. Its earlier BF16-tower upload was the size of ours. We measured only our own conversion.

**llama.cpp profiles and the quality reference:**

| File | Bytes | Role |
|---|---:|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,629,759,456 | Also the 256K and 512K llama.cpp profiles |
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,663,309,504 | The 1M profile. KLD 0.0237 with q4_0 KV |
| `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 13,631,778,016 | Measured only (KLD 0.0148 with q8_0 KV) |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22,867,451,616 | The reference for every KLD number |

Thinking Machines' own release (NVFP4 + MXFP8 safetensors, 19.5 GB, plus a 0.6 GB MTP head) is what vLLM and SGLang load. It doesn't fit a useful context in 24 GB, so we didn't serve it.

## What we found

1. **Only llama.cpp forks and NInfer-all run Inkling 2 Mini in 24 GB today.**
   - vLLM ([#69028](https://github.com/vllm-project/vllm/pull/69028)) and SGLang ([#51926](https://github.com/sgl-project/sglang/pull/51926)) support is unmerged.
   - They load the native 19.5 GB checkpoint.
   - SGLang's verified recipe for a 32 GB RTX 5090 already caps the context at 64K.
2. **llama.cpp: the relative-position bias is the memory trap.** Unsloth's release builds materialise a dense bias over the whole cache, which comes to 26 GB at 262K.
   - Unsloth's unreleased PRs #385 and #386 fix most of it.
   - Our [five patches](patches/llama.cpp) do the rest. They allow banded flash attention on quantized KV with in-kernel dequantization, and build the band mask once per graph instead of once per layer. At 256K that cuts the compute buffer from 2,394 to 377 MiB.
   - The result is **512K** with Q4_K_XL and q4_0 KV, and **1M** with IQ3_XXS and q4_0. At 968K tokens all three planted facts came back exact. Details: [research/2026-11-20-llama-cpp-night.md](research/2026-11-20-llama-cpp-night.md).
3. **NInfer-all is 1.5–1.7× faster than that llama.cpp, but only up to about 200K.** Its Inkling executor keeps the KV cache in F16. Its prompt attention is a scalar kernel whose cost grows with the square of the context: a 387K prompt (with 8-bit KV) averaged 251 tok/s and took 26 minutes.
4. **4- and 8-bit KV for the 8 global visits** (`NINFER_INKLING_KV_Q4=1` / `_Q8=1`).
   - The format is llama.cpp's q8_0 or q4_0 block, written in the K/V kernel and dequantized into the attention kernel's shared-memory tile. 8-bit is 17 KiB a token instead of 32; 4-bit is 9 KiB.
   - The 4-bit cache rotates K, V and Q with a 128-point Walsh-Hadamard transform. There is no RoPE, so q·k is unchanged, and the attention output is rotated back.
   - Mean NLL over 131K tokens (English fiction, Swedish Wikipedia, code; 32K windows) against F16: **+0.026% (8-bit), +0.051% (4-bit), +0.095% (4-bit without rotation).**
5. **Far keys on tensor cores.**
   - In a prompt chunk, every key more than 1,024 positions before the chunk is past Inkling's relative-bias table: there the score is a plain q·k and every key is visible.
   - Those keys now go through an m16n8k16 FlashAttention-style kernel (F16 inputs, FP32 accumulation, exp2 online softmax).
   - The nearby keys stay in the original kernel, with the bias. NInfer's own split-combine kernel merges the two parts, adding the sink and the gate.
   - Long prompts are **5× faster** (387K: 251 to 1,248 tok/s), and NLL matches the scalar path within rounding (64K windows: 1.43320 against 1.43349).
   - **One trap: F16 underflow in P.** Diffuse heads give many keys a small weight. Rounded to F16, a weight more than about 2⁻¹⁴ below the row maximum becomes a subnormal (or zero) in the P·V product, while the FP32 row sum still counts it. That output mass is lost in proportion to the number of far keys. Perplexity didn't show it, and retrieval at 387K still worked, but at 694K the thinking drifted into repeating the document. The second patch computes P as `exp2(s − m + 15)` (at most 2¹⁵) and reports `m − 15` for the split, so the combine is unchanged. After it, 694K and 968K answer exactly.
6. **More decode splits.** The executor split a decode step's global attention into 20 key ranges on this 82-SM card, which left most of it idle at long context. With `NINFER_INKLING_DECODE_SPLITS=128`, decode at 124K goes from 58 to 78 tok/s and at 387K from 28 to 48, with no cost at short context.
7. **The DSpark drafter doesn't pay here.**
   - In llama.cpp it loses at every depth: 52–68 against 71–73 tok/s.
   - In NInfer-all it gains little at the release's temperature 1.0, judging by the author's measurements.
   - Its own full-context F16 cache costs about 4 KiB a token, which on this card is the difference between 425K and 311K at 8-bit KV.
   - We serve without it.
8. **1M on NInfer-all, with the IQ4_XS weights.**
   - With 4-bit KV and `--expert-residency host`, the experts live in pinned host memory with an elastic GPU cache: all of them stay on the GPU while the context is short, and the cache shrinks as the KV grows. Short-chat decode drops only from 122 to 114 tok/s.
   - A 968K-token prompt reads at 812 tok/s (20 min, against llama.cpp's 37 min with 3-bit weights) and decodes at 24.4 tok/s, and the planted fact came back exactly, at depths 0.5 and 0.17. Before the P fix above, the same run read the document and then lost the fact.

## The model, briefly

- **Speed and quality on agent work.** It is fast and strong on agent and coding work. On [Thinking Machines' benchmarks](https://huggingface.co/thinkingmachines/Inkling-2-Mini) it is about level with Qwen3.8-27B and far ahead of Gemma 4 31B.
- **Our test set, against Muse Glimmer 30B** (the battery we used for Muse Glimmer; [results/quality.md](results/quality.md)):
  - Inkling matches it on maths, logic, facts, code and Swedish grammar, at 128/129 auto-graded items.
  - It says "I don't know" about made-up subjects 8 times out of 9.
  - It loses a blind Swedish writing comparison 3–9: its Swedish is correct but sounds translated.
- **It thinks long and sometimes loops.** On NInfer-all, `--reasoning-loop conclude` stops a looping reply after about 2,560 thinking tokens, with no answer: Inkling can't be made to close its thinking early. On other engines, cap the output tokens.
- **It reads some planted secrets as credentials.** Asked to retrieve an "access code" from a long document, it sometimes refused. Our retrieval tests plant "catalog numbers" instead.

## Build it

[RECIPE.md](RECIPE.md) is the full setup, from an empty container to the served model:

1. An LXC container with the GPU passed in. Then CUDA 13.2.2 or newer. 13.2.0 and 13.2.1 miscompile some ggml kernels for `sm_120a`.
2. NInfer-all at the pinned release with the two patches.
3. The model files at pinned revisions, converted to a NInfer artifact.
4. The serving unit (1M, experts in host RAM), and optionally the web panel.

Optional extras: the llama.cpp profiles for 512K and 1M.

| Path | What it is |
|---|---|
| [`patches/ninfer-all/`](patches/ninfer-all) | 4/8-bit KV, tensor-core far keys, decode splits, and the P-range fix (two commits, `git am`) |
| [`patches/llama.cpp/`](patches/llama.cpp) | The pinned PR list for Unsloth's mix and our five banded-attention patches |
| [`patches/ninfer-webui/`](patches/ninfer-webui) | Image capability and metrics compatibility for a NInfer web panel |
| [`scripts/`](scripts) | System setup, download, build, convert, serve |
| [`config/systemd/`](config/systemd) | Serving units: NInfer-all 736K, NInfer-all 1M (experts in RAM), llama.cpp 256K / 512K / 1M |
| [`bench/`](bench) | Speed, fit, KLD, retrieval, image and quality tests |
| [`results/`](results) | Measurements behind every number here |
| [`research/`](research) | Engine survey, architecture and long-context notes, the two working reports |

## Caveats

- **One card, one request.** These numbers come from a 175 W mobile GB203 serving one request at a time. Desktop cards have more bandwidth and power. NInfer-all's author measured a desktop RTX 5090 at 182 tok/s decode.
- **Retrieval is single-fact.** Every long-context test plants three facts and asks for one. Inkling's own MRCR score (several look-alike facts at 256K–512K) is 46%, so don't expect perfect recall of near-duplicates at length.
- **Prefix reuse differs between engines.** NInfer-all resumes from states kept at turn boundaries, so a growing conversation is reused. A different question at the end of the same long user message is read again from the start; llama.cpp reuses it.
- **The patches are ours,** not upstream's. Each new path can be switched off with an environment variable (`NINFER_INKLING_FAR=0`, `NINFER_INKLING_KV_ROT=0`, or no `NINFER_INKLING_KV_*` at all), which gives the released behaviour.

## Credits

- [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Inkling 2 Mini and its DSpark drafter.
- [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) for the GGUFs and their [llama.cpp](https://github.com/unslothai/llama.cpp) support, including PRs #385 and #386.
- [NInfer-all](https://github.com/iamwavecut/ninfer-all) by iamwavecut and the NInfer line it consolidates.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and its contributors.
- [Project Gutenberg](https://www.gutenberg.org) for the long-context haystack, and Wikipedia for the Swedish evaluation text.
