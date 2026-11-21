# Inkling 2 Mini on NInfer-all — 21 Nov 2026

The second half of the work. The first half ([2026-11-20-llama-cpp-night.md](2026-11-20-llama-cpp-night.md)) got llama.cpp to 512K and 1M on 24 GB. That morning, NInfer-all merged Inkling 2 Mini support (03:44 UTC) and released it (2026-11-21.2, 09:41 UTC), claiming about 2× llama.cpp on every card. This day measured it on the laptop GPU, found its limits and patched them.

## 1. Build and conversion

- **Source build:** at `395ce8b85627` for `120a` with CUDA 13.2.2 (nvcc 13.2.86). NInfer-all refuses 13.2.0 and 13.2.1 for `120a`, because their `cicc` miscompiles ggml's IQ1_S/IQ2_S/IQ3_S MMQ kernels; 13.2.2 is on its good list. 1,338 targets took about 25 minutes on 8 cores.
- **Conversion:** `tools.convert --recipe inkling2_gguf` imports the UD-IQ4_XS GGUF row for row, with `mmproj-F16` (stored as BF16) and the DSpark Q8_0 drafter. The result is 1,185 objects and 16,790,806,016 bytes, exactly the size in NInfer-all's documentation. It took 126 s on 8 cores.
- **First start:** NInfer calibrated a route profile for the card (82 SMs, no built-in profile) and kept it for later starts.

## 2. Released NInfer-all against our llama.cpp

Same IQ4_XS weights, F16 KV, one sequence:

| | NInfer-all | llama.cpp mix + 5 patches | Ratio |
|---|---:|---:|---:|
| Prefill 2,048 | 3,263 | 1,897 | 1.72 |
| Prefill 10,000 | 2,630 | 1,618 | 1.63 |
| Decode 128 | 122.4 | 80.1 | 1.53 |
| Decode after 10,000 | 108.9 | 75.2 | 1.45 |

The gap is smaller than on desktop cards (the author measured 2.9× prefill on an RTX 5090), as expected on a 175 W chip with half the bandwidth. The rows are close to the RTX PRO 4500 Blackwell row in the author's table (also 896 GB/s).

## 3. The limits of the released engine

- **KV in F16 only.** The Inkling executor refuses other `--kv-dtype` values. Every token costs 32 KiB in the 8 full-attention visits, plus about 4 KiB for the DSpark drafter's own full-context cache. Startup fit about 180K tokens with the drafter and 213K without.
- **Scalar prompt attention.** A prompt chunk's attention ran 8 rows per block on CUDA cores, with butterfly shuffles for every key. On a long prompt the cost grows with the square of the context: with an 8-bit cache (section 4), a 387K prompt averaged 251 tok/s and took 26 minutes. That is about 5 TFLOPS effective, roughly 12% of the card's FP32 rate; llama.cpp's banded tensor-core kernel reached about 16 TFLOPS.
- **Few decode splits.** Decode attention over the full visits used 2 × SMs / KV heads = 20 key splits. At 387K that left about 160 blocks for 82 SMs, waiting on memory: 28 tok/s.

## 4. Patch 1: quantized KV for the full visits

- **Format.** q8_0 (int8 values with one FP16 scale per 32) or q4_0 (4-bit codes, two a byte, FP16 scale = signed absmax / −8): 136 or 72 bytes a slot, 128 values. The slots of a full visit become a byte plane, with strides in bytes.
- **Writing.** `kv_post` runs a block of 128 threads per (token, KV head). Each warp owns one 32-value block: it reduces the absmax, rounds the scale to FP16, and quantizes with the rounded scale.
- **Reading.** The attention kernel already staged every 16-key tile in F16 shared memory, so only the loader changed: it reads 8 codes and their block scale and writes 8 halves. The arithmetic after it is untouched.
- **Rotation (4-bit only).** K and V are rotated by the normalized 128-point Walsh-Hadamard transform before they are quantized: 7 butterfly stages through shared memory in `kv_post`. The attention kernel rotates its query (a warp holds 4 dimensions per lane: 2 stages in registers, 5 by `shfl_xor`) and rotates the weighted sum of V back before the gate and before writing split partials. Without RoPE, q·k is unchanged.
- **Elsewhere.** Prefix images, the growing KV regions of host-resident experts, and the planner's memory estimate count the smaller slots. Sliding rings, their checkpoints, the staging ring and the drafter's caches stay F16.
- **Measured.** Mean NLL on 131K tokens at 32K windows against F16: +0.026% (8-bit), +0.051% (4-bit), +0.095% (4-bit without rotation). Short-context speed was unchanged within noise.

## 5. Patch 2: far keys on tensor cores

Inkling's attention score is `scale q·k + (d < 1024 ? r·table[d] : 0)`, plus a per-head sink and a sigmoid gate on the output. For a prompt chunk starting at position `first`, every key below `first − 1024` is beyond the table for every row of the chunk, and visible to all of them. Those keys need only plain attention.

- **The kernel.** `far_attention_kernel`, per CTA, takes 32 chunk rows × 3 query heads of one KV head: 96 rows, 6 warps of 16.
  - Q comes from a small kernel that writes the scaled (and, under rotation, rotated) queries as F16. It is held in A fragments for the whole loop.
  - K and V go through 64-key tiles in shared memory (F16, or dequantized from q8/q4), with rows padded to 272 bytes so that 32-bit fragment loads and `ldmatrix` are free of bank conflicts.
  - S = QKᵀ runs as 8 n-tiles × 8 k-steps of `mma.m16n8k16`, followed by an exp2 online softmax across the quad.
  - P goes from C fragments to A fragments without shuffles, and V is fed through `ldmatrix.x4.trans`.
  - The output is split 0 of the executor's partial layout `(acc, m·ln2, l)`. Under rotation, the warp rotates its rows back after writing them.
- **The near keys.** The original kernel runs on `[far_end, end]` with a new `key_begin`, writing split 1.
- **The merge.** `attention_combine_kernel`, written for decode splits, merges the two with the sink and the gate. Nothing else in the executor changed. `far_end` is rounded down to a whole 64-key tile, and the path is used only for chunks without branches and with more than 256 far keys.
- **Correctness.** NLL at 32K windows: 1.446106 against 1.445565 (F16 Q and P rounding, +0.037%). At 64K windows with 8-bit KV it is 1.433201 against 1.433492: rounding in both directions, no systematic shift.
- **Speed.**
  - 64K prefill average: 1,163 → 2,515 tok/s.
  - 124K prompt: 652 → 1,749 tok/s.
  - 387K prompt: 251 → 1,248 tok/s (26 → 5.2 min).
  - 10K prompt: 2,630 → 2,941 tok/s.
- **Not done.** No pipelining: tiles load synchronously, and 2 CTAs per SM hide the latency. The prompt chunk shrinks to 512 tokens when images are on; at 64K that made no difference (2,645 against 2,616 tok/s).

## 6. Patch 3: decode splits

`NINFER_INKLING_DECODE_SPLITS=N` (1–128). At 124K: 20 splits 58.0, 48 splits 74.3, 96 splits 74.0, 128 splits 77.6 tok/s. Short context was unchanged (121.7 against 121.9). With 4-bit KV and 128 splits, decode at 387K is 48.2 tok/s, against 28.2.

## 7. Fit, drafter, images

| KV | Drafter on | Drafter off | Off, images (overlay) |
|---|---:|---:|---:|
| F16 | 180K | 213K | |
| 8-bit | 311K | 425K | |
| 4-bit | < 512K | 786K | 736K |

- **The drafter.** It costs about 4 KiB a token for its full-context F16 cache. The author's measurements on an RTX 3090 show 0.99–1.05× on an essay at temperature 1.0 and 1.24× on code, so we serve without it.
- **Images.** `--vision-residency overlay` keeps the tower in pinned host memory and borrows 156 MiB per image. The auto-sized prompt chunk drops to 512, at no measured cost. A generated test picture (three coloured squares) was answered correctly in 1.1 s.

## 8. 1M with experts in host memory, and a precision bug

`--expert-residency host` keeps the routed experts (13.1 GiB) in pinned host RAM. The KV becomes a growing region beside an elastic expert cache: at short context the cache holds every expert (3,072 slots), and as the sequence grows its KV is backed and the cache shrinks.

- **Short-context cost:** 3,292 / 2,928 tok/s prefill (unchanged) and 113.9 tok/s decode, against 121.3 with the experts on the GPU.
- **387K:** exact, 1,390 tok/s prefill, 46.9 decode.
- **968K:** the prompt read at 798 tok/s (20 min, against llama.cpp's 433 and 37 min) and decoded at 23.6 tok/s. But the answer failed: the thinking (greedy, effort low) drifted into reproducing the document's text, and `--reasoning-loop` stopped it at 3,584 tokens with 49% repeated.
- **The cause, found the same evening.** At 694K the 736K serving setup (experts on the GPU) failed the same way, so the problem was neither the host-expert mode nor 1M. The far kernel rounded P = exp2(s − m) to F16 for the P·V product. In diffuse heads most of the keys sit more than about 14 (log2) below the row maximum: as F16 they become subnormals or zero, while the FP32 row sum l still counts them. The output lost mass in proportion to the number of far keys. That was invisible in perplexity at 32K and 64K windows, and retrieval at 387K still worked.
- **Patch 0002** computes P = exp2(s − m + 15), at most 2¹⁵ (F16 max 65,504), and reports m − 15 for the split, so acc and l carry the same factor and the combine kernel is unchanged. NLL at 32K windows moved by rounding only (4-bit 1.446725, 8-bit 1.446053).
- **After the fix:** 694K exact (951 tok/s prefill, 32.6 decode), and 968K with experts in host RAM exact (812 tok/s, 19.9 min; 24.4 tok/s decode). A second 968K run with the fact at depth 0.17 was also exact (810 tok/s, 24.7 decode).

## 9. Serving notes

- **Format.** NInfer-all returns llama.cpp-style `timings`, so llama-server clients and our tests work unchanged. It checks the model id. Its `/metrics` are `llamacpp:*` plus `ninfer:*`.
- **Prefix reuse.** A sequence resumes from states kept at turn ends. A growing conversation is reused; a new question at the end of the same long user message is read again in full.
- **Loops.** `--reasoning-loop conclude` checks every 512 thinking tokens for repeated passages, closes the thinking and lets the model answer. `--default-max-tokens` caps requests that set no limit.

## 10. Quality first

After 1M worked, the question became which weights and KV to serve. Retrieval and speed were settled; quality was measured with `ninfer-perplexity`.

- **The KV cache.** At a 196K window, the 8-bit cache scores 2.192344 against F16's 2.192467: rounding level. The 4-bit cache scores 2.194444, +0.090%, against +0.05% at 32K windows. Its cost grows with the window, as the noise of more keys adds up in the softmax.
- **The weights.** UD-Q4_K_XL scores 1.445335 against IQ4_XS's 1.445798 at 32K with F16 KV (−0.03%), and 2.192057 against 2.192344 at 196K with 8-bit KV. That agrees with llama.cpp's KLD against Q8_K_XL: 0.0090, at the noise floor, against 0.0096.
- **The fit.** Q4_K_XL is 1.9 GB larger. With the experts on the GPU it holds under 327K at 8-bit. With `--expert-residency host` it starts at 1M with 8-bit KV, and the elastic cache trades experts for KV as a conversation grows.
- **Speed.** Short chats: 112.0 tok/s (102.1 after 10K), against 114.9 (104.2) for IQ4_XS with 4-bit and the experts in host RAM. Prefill at 10K: 2,922 tok/s. At ~477K: 1,220 tok/s prefill and 38.3 decode, against 1,258 and 41.2. At 968K: 779 and 19.3, against 812 and 24.4. Deep contexts leave less room for the expert cache.
- **Hard retrieval.** Both setups answered all six questions: four decoys at depths 0.3 and 0.6, and a two-step alias lookup, at ~187K and ~475K tokens. Muse Glimmer 30B, for comparison, failed the same kinds of questions at 94K.
- **Decision.** Serve Q4_K_XL with 8-bit KV at 1M with the experts in host RAM. It has the lowest loss at every window we measured, for 2–4% of speed in normal use. The IQ4_XS 4-bit unit stays as the fastest option.

