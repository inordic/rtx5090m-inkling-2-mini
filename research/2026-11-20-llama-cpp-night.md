# Inkling 2 Mini on llama.cpp: 512K and 1M on an RTX 5090 Laptop GPU (24 GB) — night run 20–21 Nov 2026

The llama.cpp half of the work. The NInfer-all half, which replaced it as the serving engine, is in 2026-11-21-ninfer-all.md.

## Result in one paragraph

Inkling 2 Mini runs with **512K context** on one 24 GB card, at the original model's quality for weights and a small measured cost for the KV cache. The engine is Unsloth's llama.cpp fork rebuilt from git with two unreleased Unsloth fixes and five patches of ours. A **1M** context also works: with the 3-bit IQ3_XXS weights and q4_0 KV, a 968K-token prompt was read in 37 minutes and all three planted facts came back exactly; follow-up questions on the cached document take 13–15 s. Without our patches the same card stops at about 64K–128K.

## What the model is

- Thinking Machines' Inkling 2 Mini, released 20 Nov 2026, Apache 2.0. 26.2B MoE, 3.4B active per token (5.4B effective, because layers 6–17 run three times). 128 experts, top-8. 24 layers: 20 local (sliding window 1024) and 4 global (5, 11, 17, 23). No RoPE: a learned relative bias over 0–1023 tokens plus log-scaled queries on the global layers. Vision input. Native 1M context. Released in mixed NVFP4 + MXFP8 (18.2 GiB), with a 3-layer DSpark block drafter.
- KV cache: every loop pass keeps its own KV, so 8 global caches: 32 KiB per token at f16, 17 KiB at q8_0, 9 KiB at q4_0. The 40 sliding layers add a fixed ~240 MiB.

## Engines

- Only Unsloth's llama.cpp fork runs Unsloth's GGUFs (arch `inkling2`). Upstream llama.cpp merged a different layout (`inkling2_loop`) at 22:01 UTC on release day, without DSpark and without the memory fixes. vLLM and SGLang support is unmerged, and their recipes need 32 GB+ (SGLang caps a 32 GB desktop 5090 at 64K). So llama.cpp it is.
- Unsloth's release builds (b12568/b12572) build a dense relative-bias mask: compute buffer ~ context × batch × heads (26 GB at 262K). Unsloth's PRs #385 (chunked) and #386 (banded flash attention) fix it, but were not in any release yet. We rebuilt the fork's mix from git: upstream b12572 + the same 28 pinned PRs in manifest order + #385/#386 (scripts/03-build-mix2.sh).

## Our patches (all on top of #386; patches/llama.cpp)

1. `banded-qkv`: banded flash attention accepts quantized KV (q8_0, q5_1, q5_0, q4_1, q4_0); #386 allowed f16/bf16 only.
2. `banded-qload`: the banded tensor-core kernel dequantizes q8_0/q4_0 tiles while loading them into shared memory, so no F16 copy of the layer's KV is needed (bit-identical to the copy path: KLD 0.008818 both).
3. `fattn-qvec`: standard flash attention on a big quantized cache (≥ 32K cells) uses the vector kernel for ≤ 32 rows, avoiding a runtime F16 copy of the whole cache (~2 GiB at 512K) on short prompt tails.
4. `banded-noreserve`: the CUDA buffer type no longer reserves an F16 K+V copy for every banded node (6.75 → 4.7 GB at 512K).
5. `banded-mask-once`: the model graph copied the n_kv × n_tokens F16 mask for every layer (~16 bytes per cell per token); now one view per graph. Compute buffer at 256K: 2,394 → 377 MiB.

## Quality (mean KLD vs UD-Q8_K_XL with f16 KV; English fiction + Swedish Wikipedia + code, 4 × 32K tokens)

Noise floor (same model and KV, other batch size): 0.0087–0.0090.

| Weights + KV | KLD | Same top token |
|---|---|---|
| Q4_K_XL + f16 | 0.0090 | 96.6% |
| Q4_K_XL + q8_0 | 0.0089 | 96.6% |
| IQ4_XS + q8_0 | 0.0096 | 96.5% |
| Q4_K_XL + q4_0 | 0.0126 | 95.9% |
| Q3_K_XL + q8_0 | 0.0148 | 95.8% |
| Q3_K_XL + q4_0 | 0.0176 | 95.3% |
| IQ3_XXS + q8_0 | 0.0212 | 94.9% |
| IQ3_XXS + q4_0 | 0.0237 | 94.5% |

- UD-Q4_K_XL is indistinguishable from Q8: the experts are the original NVFP4 in both.
- q8_0 KV is free; q4_0 KV costs a little; the Hadamard KV rotation (on by default for quantized caches) cuts q4_0's cost by a quarter (0.0161 without).

## Fit (GPU memory, --fit off, mix2q5)

| Context | Weights + KV | GPU |
|---|---|---|
| 256K | Q4_K_XL + q8_0 | 21.6 GB |
| 512K | Q4_K_XL + q4_0 | 22.0–22.4 GB |
| 512K | Q3_K_XL + q8_0 | 22.6 GB |
| 1M | IQ3_XXS + q4_0 | 21.7–22.5 GB |

## Long-context retrieval (three planted codes, ask for one, reasoning effort low)

| Setup | Tokens | Result | Prefill avg | Decode |
|---|---|---|---|---|
| Q4_K_XL f16 KV, 128K | 15K / 60K / 120K × 3 depths | 9/9 | 1,528 / 1,415 / 1,297 tok/s | 69 / 60 / 50 tok/s |
| Q4_K_XL q4_0, 512K | 230K | ok, exact | 986 tok/s | 39 tok/s |
| Q4_K_XL q4_0, 512K | 470K | ok, exact | 704 tok/s (11 min) | 26 tok/s |
| IQ3_XXS q4_0, 1M | 968K | empty answer (see below) | 432 tok/s (37 min) | 14.5 tok/s |
| IQ3_XXS q4_0, 1M, "catalog number" | 968K | 3/3 exact (asked at depths 0.5, 0.83, 0.16) | 433 tok/s (37 min) | 14.5 tok/s |

- Inkling refuses "access code" needles as credentials now and then ("I can't provide that"); the test now plants "catalog numbers".
- Follow-up questions on an already-read document reuse the prompt cache: 515 new tokens instead of 60K (1.7 s).

## Speed (UD-Q4_K_XL, short context)

- Prefill 1,595 tok/s at 2K, 1,520 at 24K (mix2; the release build: 1,482 / 1,174). Decode 71–75 tok/s.
- The DSpark drafter loses at every depth (n = 1..7: 52–68 tok/s vs 71–73 without). One draft step costs about two plain steps; acceptance 30–71%.
- ubatch sweep (q4_0 KV, 4K prompt, mix2q5): ub 256 / 512 / 1024 / 2048 / 4096 = 1,623 / 1,712 / 1,776 / 1,621 / 1,991 tok/s on an empty cache, but 1,312 / **1,340** / 1,296 / 1,135 / 913 tok/s on top of 32K. The default ub 512 is best once there is context, so the units keep it.
- Decode by depth (ub 2048): empty 75–76 tok/s for f16, q8_0 and q4_0 alike; at 64K 59 tok/s for all three; at 256K 37 tok/s (q4_0). Quantized KV costs no decode speed.
- Not done: a decode kernel profile (the GPU was needed elsewhere).

## Quality vs Muse Glimmer (same battery as 16 Nov; details in bench/quality/RESULTS.md)

- Auto-graded 128/129 vs Muse 129/129; Swedish facts and grammar 35/35; says "don't know" on made-up subjects 8/9 (Muse 9/9); no over-refusals.
- Swedish/English writing, blind judge: Muse 9, Inkling 3. Inkling's Swedish is correct but sounds translated; idioms, poems and a warm, supportive tone are weak.
- Agent mock harness: 4/12 tasks, same as Muse; 0 errors.
- About twice the tokens per answer at the default high effort (median 6.6 s vs 1.4 s); one reasoning loop hit the 8,192-token cap.

## Agent / tools

- Tool calling works (low effort, reasoning sent back): 0 errors, 0 invalid arguments, 0 markup leaks; 4 of 8 tasks done.
- Reasoning effort is a template setting: none 0.0 … low 0.2, medium 0.7, high 0.9 (the default), max 0.99.
