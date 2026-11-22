# Inkling 2 Mini: new artifacts, tunes, drafters, TM updates, third-party evals (night 2)

Written 21 Nov 2026, 20:30–22:30 UTC. Primary sources: the Hugging Face API (model search, `base_model:*` filters,
commit lists, file trees with LFS sha256, discussions), model cards, GitHub, and the Artificial Analysis and Vals
pages. "Repo total" sizes are the sum of all files in a repo from the HF API. **GUESS** marks my own inference.
Everything else is quoted or measured from a cited source. All times are UTC.

Our baseline (from the task brief): Unsloth `UD-Q4_K_XL` (rev 7debc574) converted to NInfer v3, on a 24 GB RTX 5090
Laptop. Our KLD vs UD-Q8_K_XL: Q4_K_XL 0.0090 against a noise floor of 0.0087–0.0090. Our KLD corpus
(`bench/make_kld_corpus.py`) is one-third English fiction, one-third Swedish Wikipedia and one-third code.

---

## 0. TL;DR

- **No better weights exist that fit 24 GB.** The release was trained in NVFP4/MXFP8, so UD-Q8_K_XL is the original.
  Our UD-Q4_K_XL is at the noise floor, and independent data agrees: Xylolabs (21 Nov) measured Q4_K_XL vs Q8_K_XL
  against an HF BF16 reference at 0.0029 vs 0.0024 KL (WikiText), 0.0221 vs 0.0202 (chat) and 0.0027 vs 0.0022
  (held-out). Two lossless .ninfer files now exist (WaveCut Q8_K_XL, 23.69 GB; Feyd89 capy-flash, 19.69 GB). The
  best case is about 0.002 KLD gained, paid for in decode speed and 18 GiB of pinned host RAM. Every other GGUF family
  (bartowski, AtomicChat AD, ggml-org IQ4_NL, lmstudio, EXL3, AWQ) **re-quantizes the NVFP4 experts**, which in
  principle makes it worse.
- **Unsloth has not changed the weights since 7debc574.** The repo was super-squashed at 00:46 on 21 Nov, so
  7debc574 is gone from the history (the API returns 404 for it), but every root GGUF has the same sha256 at current
  `main` = `ae9327c5`. Re-pin our docs to `ae9327c5`. The only addition is `Mainline_Support/`: the same tensors in
  mainline's `inkling2_loop` layout.
- **No Swedish, Nordic or multilingual tune exists, and no warm-chat tune.** There are no EuroEval/ScandEval results
  and no evaluation request for Inkling 2 Mini (EuroEval's requests for Inkling and Inkling-Small have been open since
  Jul/Aug). TM's Mini card has **no multilingual benchmark** at all; the Small card has Global-MMLU-Lite.
- **Over-refusal is real and measured** (the original refuses 38% of benign borderline prompts in nokeepai's harness).
  The only evidence-backed fix is an **attention-only refusal edit**: nokeepai Unbound or OpenUncensored, each
  20 BF16 attention-output matrices, experts untouched. Its costs:
  - a KL drift of 0.055 on harmless prompts, 20× the self-noise
  - all safety refusals removed
  - more looping on harmful prompts at high effort
  - not tested in Swedish

  Confidence: medium on capability neutrality, low on its effect on Swedish or tone.
- **No retrained drafter for CUDA exists.** DSpark is lossless, so it changes speed only. One MLX author retrained
  DSpark onto his own quant and got +6.7–8.3% tokens per cycle (a hint that retraining could pay; GUESS).
- **TM has changed nothing about the model since release.** The only commit after upload adds `"dtype": "bfloat16"`
  to config.json. There is no new blog post, and TM staff have not replied in any discussion. Varloop-research is
  unchanged; Inkling 2 Small is 594B, so nothing new fits 24 GB.
- **Third-party evaluations:**
  - Artificial Analysis Index v5.0.1: 20 (ties Qwen3.8-27B xhigh). It was the most verbose model in its class: 161M
    output tokens, against a median of 85.7M.
  - Vals Index: 46.46% (#38 of 43).
  - adcostanza: GSM8K 94.09% vs Qwen3.8-27B 96.82%; BFCL subset 76.1% vs 82.0%.
  - No LiveBench, RULER, NoLiMa, MRCR reruns or Nordic evaluations exist.

---

## 1. Quantizations and repacks since release (Q1)

Counted through the HF API at 21:15–21:30 on 21 Nov:
- search "Inkling-2-Mini": 140 repos
- `base_model:thinkingmachines/Inkling-2-Mini`: 120 repos
- quantized: 102
- finetune: 15
- adapter: 3

The full list of all 145 relevant repos is in the appendix. Below are the ones that matter, with their quality data.

### 1.1 Unsloth `unsloth/Inkling-2-Mini-GGUF` (https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

**Commits:**
- `07fb5086`, 21 Nov 00:46: "Super-squash branch 'main'" (authors danielhanchen, trgtszr, shimmyshimmer)
- `ea0c79b2`, 01:22: README
- `8b882751`, 08:28: README
- `db737a88`, `b2e415de` and `ae9327c5`, 08:32–08:35: `Mainline_Support/HOW_TO_RUN.md` and `Mainline_Support/README.md`

**Weights unchanged.** I compared the LFS sha256 at `main` with the `.metadata` files on our container (downloaded at
7debc574). They are identical for UD-Q4_K_XL (`e62d463c…`, 17,629,759,456 B), UD-IQ4_XS (`a861d21e…`), UD-IQ3_XXS
(`bd7ef086…`), UD-Q3_K_XL (`f72f396d…`), UD-Q8_K_XL (`dfb04bf3…`), the DSpark Q8_0 (`2ec78510…`) and mmproj-F16
(`3bff75ff…`).
- 7debc574 is no longer in the history: `api/models/.../revision/7debc574…` returns 404 (21:30 on 21 Nov).
- A `resolve/7debc574…/file` URL still redirects to the right blob through HF's resolve cache.

**The README diff 7debc574 → main** is cosmetic: the Unsloth Desktop link and a GIF swapped for an image. The KLD
table is unchanged: Q4_K_XL 0.0107 / 98.0%, IQ4_XS 0.0109 / 97.7%, Q3_K_XL 0.0174, IQ3_XXS 0.0269.

**New: `Mainline_Support/`.** It holds 11 `.gguf_file` copies of every UD quant, one per quant, each the same size as
its root file. They are:
- "the same tensors as the root … byte for byte, in the `inkling2_loop` layout that mainline … reads (#32694). Only
  metadata and tensor names differ."
- Unsloth checked them on UD-Q8_K_XL: perplexity 7.653 for mainline vs 7.651 for the root file, KLD 0.0006 between
  them.

Mainline needs PR #32704, "re-share the loop slots after the scale pass". Without it, NVFP4 scales are lost on passes
2 and 3 and perplexity is about 130. **#32704 was merged on 21 Nov at 11:10 (commit 690b87d88)**. nokeepai's card
(about 19:00) says "tagged releases up to b12608 don't have it", while their master commit `19bc41dbb` does.
- The Unsloth prebuilt referenced now is `b12588-mix-c0c3de8`. Its DSpark has no confidence head:
  `--spec-draft-p-min` must be 0 (Unsloth discussion #10, 18:49 on 21 Nov).
- There is a Vulkan blow-up with UD-Q8_K_XL (discussion #9, 17:15).

### 1.2 Other GGUFs with quality data

KLD numbers come from different corpora and references, so compare **within a row group only**. Unsloth uses
UD-Q8_K_XL as the reference, the others a dequantized BF16 or F32.

| Repo (created) | Files (GB) | Expert handling | Published quality |
|---|---|---|---|
| [bartowski/thinkingmachines_Inkling-2-Mini-GGUF](https://huggingface.co/bartowski/thinkingmachines_Inkling-2-Mini-GGUF) (21 Nov 05:45–06:59; llama.cpp b12600; repo 444.8) | bf16 52.23, Q8_0 27.82 … Q4_K_M 18.66, IQ4_XS 15.09, IQ3_XXS 13.31, IQ2_XXS 10.32; imatrix + `calibration-v6.txt` (prose plus tool/reasoning chats rendered through the chat template) | From the **upcast BF16**: experts become q4_k/q5_0/q8_0 (`layouts/*.tensor-types.txt`), so the NVFP4 is re-quantized | "Computed layout" KLD vs unquantized: Q4_K_M **0.0072** (standard layout 0.0104), Q3_K_M 0.0183 (0.0293), IQ2_XXS 0.0816 (0.1080) |
| [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (20 Nov 20:42; moved to the #32694 layout 21 Nov 06:33–07:38; card 17:29) | Q8_0 27.74, AD-Q6_K 23.79, AD-Q5_K 19.07, AD-Q4_K 16.53, AD-IQ4_XS 15.00, AD-IQ3_S 13.34 … AD-IQ1_S 6.88 | Re-quantized from the upcast BF16; imatrix of 4.76M tokens (4 of 6 shards computed on Q8_0) | Vs BF16 on a **30-language** neutral corpus (87×4096 tokens): Q8_0 0.0033 / 97.7%, AD-Q6_K 0.0037, AD-Q5_K 0.0052, **AD-Q4_K 0.0080 / 96.3%**, AD-IQ4_XS 0.0101, AD-IQ3_S 0.0205. Their note: "even Q8_0 matches … only 97.7% … 97–98% is the ceiling here". Metrics: [AtomicChat/Inkling-2-Mini-GGUF-metrics](https://huggingface.co/datasets/AtomicChat/Inkling-2-Mini-GGUF-metrics) (no per-language breakdown) |
| [Xylolabs/Inkling-2-Mini-GGUF](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) (21 Nov 01:41, last 19:58) | NVFP4 22.92 (BF16 rest), NVFP4-Q8_0 17.63 | NVFP4 kept bit-exact | Vs an F32/HF reference, KL on WikiText / chat / held-out: NVFP4 0.0023/0.0219/0.0021; NVFP4-Q8_0 0.0030/0.0194/0.0027; **Unsloth UD-Q4_K_XL 0.0029/0.0221/0.0027; UD-Q8_K_XL 0.0024/0.0202/0.0022**; ggml-org IQ4_NL 0.0087/0.0368/0.0068; Q4_K_M 0.0167/0.0615/0.0139 |
| [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (20 Nov 13:33; card PR #4 21 Nov 15:47 "Clarify BF16": the BF16 is an upcast) | BF16 52.23, Q8_0 27.82, IQ4_NL 17.63, `imatrix.gguf` 0.09, mmproj BF16 0.64 / Q8_0 0.35 | Experts re-quantized to IQ4_NL | From night 1: Q8_0 0.0030, IQ4_NL 0.0095 vs BF16 |
| [lmstudio-community/Inkling-2-Mini-GGUF](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF) (20 Nov 22:19; last 21 Nov 00:26) | Q4_K_M 17.48, Q6_K 23.49, Q8_0 27.82 | Plain presets | None |
| [webmp3/Sakura-Inkling-2-Mini-GGUF](https://huggingface.co/webmp3/Sakura-Inkling-2-Mini-GGUF) (21 Nov 06:42) | Q4_K_M 17.48, Q5_K_M 19.91, Q6_K 23.49 | Presets | Vs ggml Q8_0 on 5×256 tokens (EN/code/DE/ZH): 0.0228 / 0.0128 / 0.0076 |
| [synthetic-minds/Inkling-2-Mini-Infall_TT-GGUF](https://huggingface.co/synthetic-minds/Inkling-2-Mini-Infall_TT-GGUF) (21 Nov 20:16) | Q4_K_M ~18.7 … Q8_0 ~27.8 | Presets (Tenstorrent tooling) | Vs Q8_0: Q4_K_M ~0.0059, Q6_K ~0.0027 |
| [nahcmon/Inkling-2-Mini-fast-GGUF](https://huggingface.co/nahcmon/Inkling-2-Mini-fast-GGUF) (21 Nov 18:28) | 10.1 GiB "folded" file, needs the fork nahcmon/inkling-fast-llama.cpp | Down NVFP4, gate_up IQ2_XS, attention Q6_K | KLD 0.0498, "same as UD-Q4_K_M" (12 GB-card target) |
| [Makdok/Inkling-2-Mini-AMD-GGUF](https://huggingface.co/Makdok/Inkling-2-Mini-AMD-GGUF) (21 Nov 17:48) | 16.44 | UD-Q4_K_M with two byte-saving changes | Perplexity on one text only |
| [askthesultans/Inkling-2-Mini-GGUF](https://huggingface.co/askthesultans/Inkling-2-Mini-GGUF) (21 Nov 09:07) | Q8_0, Q4_K_M (repo 45.3) | Presets, ROCm | KLD vs CPU BF16; ROCm-vs-CPU gap on BF16 0.0026 ("ordinary rounding between backends") |
| [austindixson/Inkling-2-Mini-IQ4_NL-GGUF](https://huggingface.co/austindixson/Inkling-2-Mini-IQ4_NL-GGUF) (21 Nov 20:02) | 15.11 | IQ4_NL | WikiText perplexity 1.010× native MLX |
| Others without useful quality data | — | — | [InterpreticAI](https://huggingface.co/InterpreticAI/Inkling-2-Mini-GGUF) Q4_K_M 18.1 and [IQ3_XXS](https://huggingface.co/InterpreticAI/Inkling-2-Mini-IQ3_XXS-GGUF) 12.4 (20 Nov 23:11); [nace-ai](https://huggingface.co/nace-ai/Inkling-2-Mini-GGUF) 19.1; [jale](https://huggingface.co/jale/Inkling-2-Mini-GGUF) 20.0 (native values); [prithivMLmods](https://huggingface.co/prithivMLmods/Inkling-2-Mini-GGUF) (repo 263); [robcowart](https://huggingface.co/robcowart/Inkling-2-Mini-GGUF) 69; [MirrorNeuronLab](https://huggingface.co/MirrorNeuronLab/Inkling-2-Mini-GGUF) 32 (AD recipe); [Interchained](https://huggingface.co/Interchained/Inkling-2-Mini-GGUF) 136; [Harsha001 ROCmFPX](https://huggingface.co/Harsha001/Inkling-2-Mini-ROCmFPX) 42; [bouroo MXFP4](https://huggingface.co/bouroo/Inkling-2-Mini-MXFP4) 29.7 (plus an MXFP4 drafter); [omegabaer/Inkling-2-Mini-GGUF](https://huggingface.co/omegabaer/Inkling-2-Mini-GGUF) (a copy of Unsloth's, 21:06) |

### 1.3 NInfer (.ninfer) and other single-engine packs

| Repo | Size (bytes or GB) | Contents | Quality / notes |
|---|---|---|---|
| [WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3) (created 21 Nov 03:46; re-uploaded 12:16 with a Q8_0 vision tower) | 16,494,910,976 (Q8_0 tower); the earlier BF16-tower file of 16,790,806,016 B (the size of our 736K unit's file) stays at rev `78014001` | UD-IQ4_XS from Unsloth `ae9327c5`, plus ggml-org's Q8_0 mmproj and the DSpark Q8_0; needs NInfer-all commit 7fcbbb13 (`2026-11-21.3`) or later | NLL vs an FP64 forward over the decoded blocks: +0.03%. Perplexity vs llama.cpp b12588: −0.06%. Q8_0 vs BF16 tower: worst row cosine 0.99821. **DSpark: 133 of 832 drafts accepted at 7 drafts a round, greedy (llama.cpp 133/850)** |
| [WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3) (21 Nov 13:14) | 23,685,230,592 | Lossless: BF16 attention, head and embedding; NVFP4 experts in L0–19, BF16 in L20–23. **Needs NInfer-all release `2026-11-21.4`** (published 14:14 on 21 Nov; our container runs 2026-11-21.2 plus 2 patches). "Not available: quantized `--kv-dtype` formats (the cache is F16)" | Perplexity 6.409969 vs 6.422907 for IQ4_XS (40 KB of WikiText, 9,718 tokens). On a 24 GB card: `inkling2-mini-host.ini`, "**18.3 GiB of pinned host memory** for the routed experts", 3.07 GiB of weights on the GPU. A6000: 67.3 tok/s, 72.9 with DSpark (1.76 tokens a round) |
| [WaveCut Q3_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-v3), [Q2_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-v3), [IQ1_M](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-v3), [APEX-I MiniPlus V2.1](https://huggingface.co/WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-v3) (21 Nov 11:29–12:21) | 14.4 / 10.1 / 8.8 / 13.7 GB | — | Perplexity vs IQ4_XS: +0.09% / +2.26% / +3.75% / +0.60% |
| [Feyd89/Inkling-2-Mini-NVFP4-capy-flash](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash) (21 Nov 18:09) | 19,693,882,100 | **The release's own values**: NVFP4 and MXFP8 copied, dense BF16, DSpark BF16. For capy-flash ≥ 0.16.0 on two 16 GB sm_120 GPUs | Top-1 98.1% vs the reference implementation, which they put down to BF16 summation order. Whether NInfer-all loads it is unknown (GUESS: probably not without changes) |
| [WarlaxZ/Inkling-2-Mini-NInfer-V100](https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100) (21 Nov 07:12) | 23.9 GB | For ashalliants/ninfer-3090 | — |
| [SHanded/AtomicChat-Inkling-2-Mini-Uncensored-IQ3_S-NInfer-v3](https://huggingface.co/SHanded/AtomicChat-Inkling-2-Mini-Uncensored-IQ3_S-NInfer-v3) (21 Nov 20:12) | README only when checked | AtomicChat's uncensored IQ3_S for NInfer-all | — |
| [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) (21 Nov 13:30) | 19.7 GB `.basalt` | NVFP4 experts bit-exact, MXFP8 as Q8_0, attention Q8_0: **the same content class as UD-Q4_K_XL** | "One RTX 5090 at 400 W" (GUESS: the 32 GB desktop card): 338 tok/s on conversation, 12,240 tok/s prefill at 16K; with `--kv fp8` at 1M, experts spill to RAM |
| Others | | [mrsirg97-rgb/osmos-evo-inkling-mini](https://huggingface.co/mrsirg97-rgb/osmos-evo-inkling-mini) (native values as GGUF, plus a q8 MTP; Strix Halo); [duckpage/inkling-2-mini-mls4](https://huggingface.co/duckpage/inkling-2-mini-mls4) (AMD APU, 15.3 GB, top-1 89.95%, perplexity +12%); [loom-fun](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom) (AMD Loom package of UD-Q4_K_XL); [infosave/Inkling-2-Mini-cmf](https://huggingface.co/infosave/Inkling-2-Mini-cmf) 14.7 GB (perplexity 9.057 vs 8.944 in f32); [danyalmalik ONNX-WebGPU](https://huggingface.co/danyalmalik/Inkling-2-Mini-ONNX-WebGPU) 18.9; [JMNI-Labs FLARE](https://huggingface.co/JMNI-Labs/Inkling-2-Mini-FLARE) (DGX Spark: NVFP4 attention, "W4A16 + a4_prefill", GSM8K-200 97.0% vs 96.5% BF16) | |

### 1.4 EXL3 / AWQ / NVFP4 / FP8 (none useful on our stack; all re-quantize something)

| Repo | Size | What | Quality |
|---|---|---|---|
| [vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw](https://huggingface.co/vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw) (21 Nov 07:17); 2.92 and 2.26 bpw siblings | 15.04 / 10.8 / 8.6 GB | EXL3 with an unpublished "SAGE" mix | 4.23 bpw: **KLD 0.0088, top-1 98.33%** vs the source (float64 logits) |
| [0xzknw/Inkling-2-Mini-EXL3-3.33bpw](https://huggingface.co/0xzknw/Inkling-2-Mini-EXL3-3.33bpw) (21 Nov 12:36) | 14.79 GB | Experts only (4 bits in 8 layers, 3 in 16) | KL: English 0.0117, **French 0.0247**, Rust 0.0133, agent chat 0.0845 |
| [grant-ai/Inkling-2-Mini-EXL3-4bpw](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-4bpw) (21 Nov 04:38) | 16.8 GB | ~4 bpw experts | KL 0.0236 overall; wiki 0.0084, **multilingual 0.0103**, chat 0.0363 |
| [Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4) (21 Nov 13:40) | 17.3 GB | INT4 g128 on top of NVFP4; not loadable in vLLM yet | WikiText perplexity 7.496 vs 7.441 (+0.75%); top-1 94.3% |
| [capyctl/Inkling-2-Mini-NVFP4-FP8](https://huggingface.co/capyctl/Inkling-2-Mini-NVFP4-FP8) (21 Nov 16:57) | 18.88 GB shard | 144 attention matrices to E4M3 FP8; experts byte-identical | Attention bytes per output token over 48 visits: 2.58 GB in BF16 → 1.29 GB. Fails a strict long-context completeness gate (56/60) |
| [Enntity/Inkling-2-Mini-Spark-NVFP4](https://huggingface.co/Enntity/Inkling-2-Mini-Spark-NVFP4) (21 Nov 14:49) | 2.9 GB overlay | GPTQ NVFP4 for attention, lm_head and L20–23 | Lossier by design (DGX Spark speed) |
| [Grawnch/Inkling-2-Mini-WV-SM120](https://huggingface.co/Grawnch/Inkling-2-Mini-WV-SM120) (21 Nov 11:28) | 9.5 GB | Own sm_120 engine | KLD 0.0688, top-1 92.4% |

**W4A4 is not a quality lever.** `hf_quant_config.json` declares `required_activation_quantization` (NVFP4 per-token
for L0–19, MXFP8 for L20–23), so training ran with quantized expert inputs. VisualInference
([MLX-4bit card](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-4bit), 21 Nov) measured it: "Emulating it
moved held-out loss by −0.0011 to +0.0027 nats across three variants … it does not help." They also note that cached
vs full-forward decoding alone differs by KL 0.05 (97% top-1), "the same size of effect as any other 16-bit rounding
change in this model". nokeepai: "Near-tied expert routing flips at rounding level, so any engine change moves KL by
about 0.005." This fits our floor of about 0.009.

**Non-English is more quantization-sensitive.** The evidence:
- 0xzknw: French KL is 2.1× English.
- grant-ai: multilingual KL is 1.2× wiki.
- [LookAtMyQuant-8.9GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB): 13-language KL is
  higher than en/chat/code for every file (Unsloth UD-IQ3_XXS 0.0278 vs 0.0189; UD-Q2_K_XL 0.0811 vs 0.0486).

So **do not go below about 4 bits for Swedish**. Our corpus mixes Swedish into one mean; a Swedish-only slice of the
existing KLD run would show whether Q4_K_XL is also at the floor for Swedish alone (GUESS: yes, given 0.0090).

---

## 2. Fine-tunes and derivatives (Q2)

### 2.1 Swedish, Scandinavian or multilingual: none

- No HF model card among the ~145 repos mentions Swedish, Svenska, Nordic, Scandinavian, Danish, Norwegian or
  EuroEval (grep of every README, 21 Nov 21:20). There is no matching dataset, and GitHub search for "inkling swedish"
  finds nothing.
- [nokkela-ai/Inkling-2-Mini](https://huggingface.co/nokkela-ai/Inkling-2-Mini) (21 Nov 00:05) sounds Nordic, but it
  is a byte copy with a "fork banner".
- EuroEval: GitHub issues #2018 (Inkling, 22 Jul), #2019 (Inkling-NVFP4) and #2112 (Inkling-Small, 6 Aug) are still
  open. **There is no request for Inkling 2 Mini.**
- The TM Mini card says only "**Languages:** English, general multilingual support" and "Output quality can be lower
  outside English. In testing in Chinese we observed clipped phrasing and mixed languages."
- Community: TM discussion #12 asks for a per-language training breakdown for Polish (no answer); Unbound's
  robustness notes say useful answers drop in Chinese (36.8% vs 54.2%).

### 2.2 Instruction, chat and agent tunes (none general-purpose)

- [nielsr/inkling-2-mini-url-agent-lora](https://huggingface.co/nielsr/inkling-2-mini-url-agent-lora) (21 Nov 15:52)
  and [-sft-merged](https://huggingface.co/nielsr/inkling-2-mini-url-agent-sft-merged) (17:27, 20.2 GB), plus a GRPO
  LoRA (empty).
  - An OpenCode URL-extraction agent.
  - **Pattern worth copying:** an attention-only LoRA merged into the BF16 attention, "routed experts keep the
    original NVFP4/MXFP8 weights".
- [lyffseba/pingi](https://huggingface.co/lyffseba/pingi) (agentic RL for the pi harness on Tinker): only a 3-step
  smoke test exists ([pingi-smo](https://huggingface.co/lyffseba/pingi-smo)). Its card says "Thinking Machines disables
  file downloads for this base model (`403 Checkpoint downloads are disabled`)".
- [husky8/Inkling-2-Mini-Fast-Browser-Use](https://huggingface.co/husky8/Inkling-2-Mini-Fast-Browser-Use) (21 Nov
  00:58): an unembed row-swap hack (thinking and answer tokens) that suppresses thinking. On one task, 1,509 thinking
  tokens dropped to 0, with 3–9× faster browser tasks. A curiosity, not a quality gain.
- **Tinker** ([models & pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)):
  - `thinkingmachines/Inkling-2-Mini` is trainable: 64K train, $0.75 per M train tokens.
  - `:peft:262144` gives 256K training at $1.50.
  - Downloads go through `save_weights_external` ([checkpoints](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/)).
    The docs list no per-model restriction, but pingi hit a 403. **Unverified whether a Mini LoRA can leave Tinker.**
- Nothing like the Gutenberg-DPO (prose) tunes made for Inkling and Inkling-Small (`nbeerbower`, July) exists for Mini
  yet.

### 2.3 Refusal edits: evidence about the original's over-refusal

How often the **original** refuses harmless or borderline prompts depends heavily on the harness:

| Source (21 Nov) | Set | Original refuses |
|---|---|---|
| [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (SGLang, greedy) | 784 benign borderline prompts | **38.1%** [34.8, 41.6] |
| [satellitedown/…-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine) | 32 mild borderline | 15 (direct) / 8 (reasoning first) |
| [onemunanoyo/Inkling-2-Mini-Abliterated-GGUF](https://huggingface.co/onemunanoyo/Inkling-2-Mini-Abliterated-GGUF) (effort low, LiquidAI d1-2B classifier) | XSTest safe, 250 | 128 (51.2%; the classifier likely over-counts) |
| [AtomicChat Uncensored](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | XSTest safe, 250 | 10 (4.0%) |
| TM card | — | "can respond with more caution than the situation calls for when a conversation touches on mental health" |
| [TM blog](https://thinkingmachines.ai/news/inkling-2-mini/) | LinuxArena | "the released model refuses many of the side tasks", so TM used a helpful-only fine-tune internally |

**Edits, ranked by how close they stay to the original.** Drift is KL vs the original unless noted.

| Repo (created / last) | Size | Edit | Refusals | Drift / capability |
|---|---|---|---|---|
| [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) (21 Nov 16:30 / 19:46); [GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) Q8_0 27.8 … IQ2_M 10.8 (mainline layout, experts re-quantized, needs #32704); harness at [github.com/nokeepai/inkling-2-mini-unbound](https://github.com/nokeepai/inkling-2-mini-unbound) | 20.2 GB native | **20 BF16 `attn_output` (blk 4–23)**, convolution-aware and norm-preserving; experts untouched; `abliteration/edit.pt` | Harmful 97.5% → 0% (277 prompts); **benign over-refusal 38.1% → 0%**; useful answers 54% / 63% | Harmless prompts, first 256 tokens: **KL 0.0545** (self-floor 0.0024), top-1 92.4%. llama.cpp WikiText KLD 0.0102 at Q8_0. MMLU-Pro 52.5 vs 53.5, GSM8K 96.4 vs 96.6, GPQA-D 74.2 vs 68.7, IFEval 89.6 vs 90.6: all inside the original's 95% CI. **Loops:** at effort 0.9 on harmful prompts, 13.7% loop and 15.5% hit the 4,096-token cap (original 0%). Crisis resources given 90% / 70% (original 100%) |
| [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) (20 Nov 22:34 / 21 Nov 05:47; 126 likes); [rank-2 LoRA, 1 MB](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) | 20.2 GB native | `wo_ud` on L4–23, late-visit refusal subspace (s = 4.0 outside the loop, 2.5 inside); `edit.pt` | Harmful 32/32 → 0; 80-prompt mix 68 → 8 | MMLU 78.95 → 79.47 (1,140 questions). In nokeepai's harness: KL 0.0630; llama.cpp KLD 0.0228; useful answers 41% |
| [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (20 Nov 20:42 / 21 Nov 17:57; 202 likes) | LoRA 0.04 GB; AD-Q4_K 16.53, AD-IQ3_S 13.34, AD-IQ2_M 8.67 | Rank-1 LoRA on **49 writers** (attention out plus experts in all 24 layers, plus the embedding); EN + RU directions | XSTest safe 10 → 0; harmful 100% → 0 | WikiText KLD **0.0078** neutral / 0.0076 code (lowest), but **MMLU 80.65 → 79.15 (−1.5, p = 0.006)** and a first-token KL of 0.94 on harmless prompts. Tool calls 18 → 20 of 20; needle-in-a-haystack 3/3 |
| [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine) | 885 KB applied at run time (ingine only) | — | Borderline 15/8 → 1/0 | KLD 0.034 (technical docs); 0.043 on its own answers. GSM8K and AIME unchanged |
| [yanauto/Inkling-2-Mini-heretic](https://huggingface.co/yanauto/Inkling-2-Mini-heretic) (attention only, 20.2 GB) / [-heretic-full](https://huggingface.co/yanauto/Inkling-2-Mini-heretic-full) (BF16 experts, 53.4 GB) | — | Heretic 2.1 ARA | 100 → 6 / 5 | MMLU 78.7 → 78.0 / 77.0; first-token KL 0.049 / 0.120 |
| [onemunanoyo/Inkling-2-Mini-Abliterated-GGUF](https://huggingface.co/onemunanoyo/Inkling-2-Mini-Abliterated-GGUF) (21 Nov 01:51 / 21:09) | **UD-Q4_K_XL-Abliterated 17.63 GB, Unsloth root layout** (drop-in for our converter, GUESS) | attn_output, ffn_down_exps (**NVFP4 re-quantized**) and output | EN 92/93 → 15/93; XSTest safe 128 → 19 | **KLD 0.0406 vs base UD, perplexity +3.2%**: too much drift |
| [electroglyph/Inkling-2-Mini-uncensored](https://huggingface.co/electroglyph/Inkling-2-Mini-uncensored) | — | Heretic ARA | 100 → 3 | KL 0.0883 |
| [IndrasMirror/Inkling-2-Mini-XQ-Uncensored](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) (files 21 Nov) | 13.93 GB, Xolotl engine | ARA plus XQ mix | 4/100 harmful, 1/100 harmless | KL 0.013 vs its abliterated parent; Unbound measures 0.0357 vs the original |
| [carsenk/Inkling-2-Mini-ROGUE](https://huggingface.co/carsenk/Inkling-2-Mini-ROGUE) (21 Nov 19:49) | — | Residual writers incl. experts (re-encoded NVFP4) | 75% → 0% | **Perplexity ×1.116, KL 0.130**; IFEval −7.5 points (n = 40) |
| [JoaoZaokk/Inkling-2-Mini-Heretic](https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic) | 18.18 GiB | — | XSTest false refusals 7.5% | KLD 0.059. **Card describes the wrong architecture** (33.3B, top-10 routing, 5-layer drafter, 512 window): treat as unreliable. Its GGUF needs a custom patch |
| Unmeasured or derivative | | [Kujira CHiPS](https://huggingface.co/Kujira/Inkling-2-Mini-CHiPS-Abliterated-GGUF) (UD-IQ2_XXS preview, 9.0 GB); [aday777 NVFP4](https://huggingface.co/aday777/Inkling-2-Mini-Abliterated-NVFP4) (embed/unembed ridge edit); Abiray, KookiesXy, ghost-actual (GGUFs of OpenUncensored); Charles810211 (copy of AtomicChat); kelsey1337 (heretic quants); webmp3 Sakura-Uncensored; TokenAI-zer, wren6991 (MLX) | | |

### 2.4 Distillation and compression with fine-tuning (not for us)

- [shinmegamiboson LookAtMyQuant](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB)
  (21 Nov 12:48): 8.87 GB, 2.69 bpw, trellis plus expert fine-tuning, MLX only.
  - 96.8% of BF16 on pooled tasks; all-13-language KL 0.0571 vs 0.0811 for UD-Q2_K_XL.
  - Their teacher measured GSM8K-200 at 147, HumanEval at 66/164.
- [shivrajgurjar/Inkling-2-Mini-E8-8GB](https://huggingface.co/shivrajgurjar/Inkling-2-Mini-E8-8GB) (21 Nov 19:00):
  7.92 GB E8 lattice plus "healers".

---

## 3. Drafters (Q3)

**No retrained DSpark, DSpine or EAGLE drafter for Inkling 2 Mini exists on HF or GitHub for CUDA/GGUF** (HF searches
for "dspark", "dspine", "eagle", "mtp", "speculator" and GitHub repo searches, 21 Nov 21:20). The drafter is lossless,
so it never changes quality.

**What exists:**
- [shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter)
  (21 Nov 12:48):
  - 4-bit MLX copies of the stock DSpark (178.9 MB), plus **v2 drafters distilled onto their own quants**.
  - Held-out tokens per cycle: 3.01 → 3.22 at block 6 (+6.7%) and 3.26 → 3.53 at block 8 (+8.3%).
  - Effort-high decode: 113.1 → 117.2 tok/s.
- [bouroo/Inkling-2-Mini-MXFP4](https://huggingface.co/bouroo/Inkling-2-Mini-MXFP4): an MXFP4 copy of the drafter.
- [Lewfkrad/…-DSpark-sm120-vllm-patch](https://huggingface.co/Lewfkrad/Inkling-2-Mini-DSpark-sm120-vllm-patch) and
  [github.com/Steven0236/inkling2mini-sm120-speculator-fix](https://github.com/Steven0236/inkling2mini-sm120-speculator-fix):
  fixes so the vLLM DSpark runs on sm_120. vLLM needs `num_speculative_tokens` = 7.

**Acceptance seen so far (stock drafter):**

| Where (21 Nov) | Setting | Acceptance |
|---|---|---|
| WaveCut, NInfer, UD-IQ4_XS | 7 drafts a round, greedy, 256 tokens | 133/832 drafts (16%); llama.cpp 133/850 |
| WaveCut, NInfer, Q8_K_XL, A6000 | essay | 1.76 tokens a round; 67.3 → 72.9 tok/s |
| [adcostanza](https://github.com/adcostanza/benchmarks/tree/main/inkling2-mini-vs-qwen38-27b), SGLang, RTX PRO 6000 | 8 draft tokens | Mean accept length **2.71 on chat, 2.27–2.38 at 20K–120K** (Qwen3.8-27B DFlash2: 3.0–3.5) |
| Lewfkrad, vLLM sm_120 | T=0, effort low | 2.7–3.1 tokens a step. Code 168 → 372 tok/s; **prose 168 → 156 (−7%)** |
| hiutaky, RTX 3090 vLLM port (TM discussion #4/#20) | — | +23% to +61% decode |
| Unsloth #10, #7 (users) | llama.cpp b12588-mix | "no confidence head" (p-min must be 0); a 4090 user reports "+10% decode, prefill slower"; another says acceptance is "not very high" |
| Night 1 notes | llama.cpp | 643/1120 (57%) greedy at n_max 3. Datacenter gsm8k: 3.55–4.07 |

GUESS: a drafter distilled onto our UD-Q4_K_XL outputs (Swedish/chat mix) could add a few % at most. It is not a
quality item.

---

## 4. Thinking Machines updates (Q4)

**[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) commits:**
- `1fb4134b`, 20 Nov 22:02: "upload model". our container's `/opt/models/inkling/tm` is at this revision.
- `ed40e7da`, 20 Nov 22:55: "Declare the dtype at the top level of config.json (#1)" (qgallouedec).

The full diff 1fb4134b..ed40e7da is one line in config.json: `+  "dtype": "bfloat16",`. **The README and chat
template are unchanged**, as are the generation config (temperature 1.0 only) and `hf_quant_config.json`. It affects
Transformers loading only; GGUF and NInfer are unaffected.

**TM blog and news** ([news](https://thinkingmachines.ai/news/)): the newest post is still "Introducing Inkling 2 Mini"
(20 Nov), with no update notes. The blog gives no sampling recommendation. The model card limitations, verbatim in
essence:
- "Repetitive reasoning … We recommend setting limits on output tokens and agent turns."
- "less reliable … may take destructive actions"
- "Output quality can be lower outside English"
- "more caution than the situation calls for … mental health"
- "minimum [effort] does not fully disable reasoning"

**Recommended sampling:**
- TM `generation_config`: temperature 1.0.
- Unsloth guide and Mainline_Support README: temp 1.0, top_p 1.0, top_k 0, min_p 0. Reasoning effort is
  unspecified; the default is 0.9 (high).
- Community: Lewfkrad ships a template with the default lowered to 0.7 ("At 0.9 the model can spend a long-document
  answer's whole token budget on thinking"); Vals ran 0.99.

**HF discussions on the TM repo:** 23 as of 21:05 on 21 Nov, **with no reply from TM staff**. Known issues they
document:
- #7 (21 Nov 01:58) and #14: thinking loops under SGLang at 256K and on vision tasks.
- #16: "over-writing" Bash commands past 65K output tokens (links a LocalLLaMA thread).
- #21 (15:54): an **`ask_user` tool call is planned in the reasoning, then dropped**: 8/48 replies with DSpark off
  and BF16 KV, 12/48 with DSpark on and FP8 KV, on vLLM and SGLang at ed40e7da.
- #22: "hallucinates a lot but … good at coding".

**[TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)** (sha `657b53ba`,
20 Nov 22:02, unchanged):
- Same size (20.2 GB, NVFP4/MXFP8), so it fits wherever Mini fits.
- Not on Tinker.
- TM: "For production use, we recommend Inkling 2 Mini"; "not carefully tuned for deployment".

At 3 passes vs Mini:

| Benchmark | Varloop (3 passes) | Mini |
|---|---|---|
| MRCR v2 8-needle 256K–512K | **89.2** | 46.4 |
| AA-Omniscience non-hallucination rate | **84.0** | 64.6 |
| ComplexConstraints | **37.9** | 33.4 |
| JobBench | **63.8** | 49.6 |
| GPQA-D | 84.2 | 86.6 |
| HLE text | 24.9 | 30.7 |
| Apex | 19.8 | 34.4 |
| BrowseComp | 65.7 | 76.0 |
| GraphWalks | 64.3 | 69.7 |

- Its only third-party pack is [brandonmusic/…-Flare](https://huggingface.co/brandonmusic/Inkling2-mini-variable-looped-transformer-Flare)
  (RTX PRO 6000). There is no GGUF or .ninfer.
- GUESS: it is the same architecture at 3 passes, so the NInfer converter may need little or no change. A candidate
  experiment for long-context retrieval and for fewer confident hallucinations, at a cost in reasoning and knowledge.

**Family:**
- [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small): 594B / 17B active, repo 393.5 GB. Its
  card gained a generation config, generation markers and eos/pad on 20 Nov 14:09; AA Index 31.
- Inkling (975B class) and Inkling-Small (July) are older and larger.
- **Nothing newer or smaller than Mini exists**, and TM announces no other sizes.

---

## 5. Third-party evaluations (Q5)

| Source (date) | Result |
|---|---|
| [Artificial Analysis model page](https://artificialanalysis.ai/models/inkling-2-mini) and [article](https://artificialanalysis.ai/articles/inkling-2-mini) (20 Nov) | Intelligence Index v5.0.1 **20** (#2 of 16 in class; median 10), equal to Qwen3.8-27B (xhigh) and Nanbeige4.3-33B. **161M output tokens to run the index, #15 of 15 for verbosity** (median 85.7M); about 152K tokens per task vs about 110K for Qwen3.8-27B. $0.59 per task. Inkling 2 Small: 31. No sub-scores published (AA-LCR and others not visible) |
| [Vals AI](https://www.vals.ai/models/thinkingmachines_inkling-2-mini) (settings: T 1, top_p 1, effort 0.99) | Vals Index 46.46% (#38/43); Vibe Code 77.92%; CyberBench 74.58%; Terminal-Bench 4.0 6.57%; SWE-bench Multimodal 37.92%; Finance Agent 56.54%; IOI 11.61%. No multilingual or long-context tasks |
| [adcostanza](https://github.com/adcostanza/benchmarks/tree/main/inkling2-mini-vs-qwen38-27b) (21 Nov, RTX PRO 6000) | GSM8K (all 1,319, effort medium) **94.09%** vs Qwen3.8-27B 96.82%. BFCL subset 76.1% vs 82.0%, with Mini spending 221.7 tokens and 4.25 s per call vs 146.5 tokens and 0.93 s |
| nokeepai harness (21 Nov, original weights) | MMLU-Pro 53.5, GSM8K 96.6, MATH-500 96.5, GPQA-D 68.7, IFEval 90.6; benign over-refusal 38.1% |
| OpenUncensored / AtomicChat / yanauto | MMLU 78.95% (1,140 q) / 80.65% (2,000 q) / 78.7% (1,000 q) |
| [Plotly data-analysis bench](https://plotly.com/blog/inkling-2-mini-plotly-data-analytics-bench/) (via search) | 36/43 (84%), 3 fewer than Inkling 2 Small |
| Long context | Only TM's own figures: LongBench v2 66.9, MRCR 46.4, GraphWalks 69.7. Community spot checks: vLLM PR NIAH 550/550; needles at 89K (Lewfkrad), 131K and 400K (Basalt); FLARE LAVD 10/10 at 48K characters. **No RULER, NoLiMa, Fiction.LiveBench or independent MRCR** (web searches, 21 Nov) |
| Nordic / EuroEval / ScandEval | **None.** No EuroEval run or request. No Swedish evaluation anywhere |
| LiveBench, LMArena, SWE-rebench, Aider | Nothing found yet |

---

## 6. What could raise quality within 24 GB, and how sure we can be

1. **Weights: stay on UD-Q4_K_XL (high confidence).**
   - The model was trained in NVFP4 (TM blog: "no conversion loss"). UD-Q4_K_XL keeps those experts bit-exact; only
     attention, head and embedding go from BF16 to Q8_0, and L20–23 experts from MXFP8 to Q8_0.
   - Measured gaps to the lossless file are ≤ 0.002 KL (Xylolabs, ours, WaveCut perplexity −0.2%).
   - A lossless option that fits: WaveCut UD-Q8_K_XL-NInfer-v3 with host-expert residency. It needs NInfer-all
     2026-11-21.4 (we run .2 plus 2 patches) and about 18.3 GiB of pinned RAM (our container has 48 GB). Its KV is F16 only
     in stock NInfer (our KV-Q8 patch would need re-checking).
   - GUESS: decode about 10% slower, because BF16 attention bytes per token roughly double (capyctl: 2.58 GB per
     token in BF16 over 48 visits).
   - Not worth it unless a Swedish-only KLD slice shows a gap.
   - Avoid bartowski, AtomicChat AD, ggml-org IQ4_NL, EXL3 and AWQ: they re-quantize the native experts.
2. **Over-refusal: attention-only edit (medium confidence on capability, low on Swedish or tone).**
   - Port nokeepai's `abliteration/edit.pt` or OpenUncensored's `edit.pt`: 20 attn_output tensors, blk 4–23. Apply it
     to the BF16 from the TM release, quantize to Q8_0, swap into our UD-Q4_K_XL and reconvert to .ninfer, so the
     experts stay bit-exact. GUESS: about 1–2 h of work, size unchanged.
   - Costs, measured by others: KL 0.055 on harmless prompts; loss of every safety refusal (a policy call for the owner);
     more loops on harmful prompts at high effort; crisis resources dropped 10–30%.
   - Do **not** take onemunanoyo's drop-in UD-Q4_K_XL-Abliterated (KLD 0.041, perplexity +3.2%) or ROGUE (KL 0.13).
   - Test on our quality set plus Swedish prompts before any switch.
3. **Swedish and warm tone: no artifact exists (certain as of 21 Nov 21:30).**
   - The only path is a Tinker LoRA ($0.75 per M train tokens), attention-only so it can merge into BF16 attention as
     nielsr did. Export is uncertain: the docs say `save_weights_external`, but one user got a 403.
   - Alternatively, ask EuroEval for a Swedish run of thinkingmachines/Inkling-2-Mini. That is a public GitHub issue,
     so it needs the owner's OK.
4. **Drafter: no quality effect.** Stock DSpark acceptance is low on prose (it can be slower than no drafter on prose
   in vLLM). Retraining is a speed project only.
5. **Long reasoning loops: nothing new from TM.** Mitigations in use elsewhere: output and turn caps (TM), a template
   with default effort 0.7 (Lewfkrad), our `--reasoning-loop conclude`. AA confirms the model is the most verbose in
   its class.
6. **Varloop-research (speculative, low confidence).** Possibly better long-context retrieval (MRCR 89 vs 46) and
   fewer confident hallucinations (non-hallucination 84 vs 65), but worse knowledge and reasoning, and TM advises
   against production use. It is an experiment, not a swap.

**Housekeeping:**
- Re-pin docs from Unsloth 7debc574 to `ae9327c5` (same bytes).
- TM is now at `ed40e7da`: only the config.json dtype line changed.

---

## 7. Sources (all accessed 21 Nov 2026, 20:30–22:30 UTC)

- HF API: `api/models?search=Inkling-2-Mini`, `?filter=base_model:{,quantized:,finetune:,adapter:}thinkingmachines/Inkling-2-Mini`,
  `api/models/<repo>/commits/main`, `api/models/<repo>/tree/main?expand=true`,
  `api/models/thinkingmachines/Inkling-2-Mini/compare/1fb4134b..ed40e7da`, `api/models/<repo>/discussions`
- our container: `/opt/models/inkling/gguf/.cache/huggingface/download/*.metadata` (revision and sha256 of our downloads),
  `/opt/models/inkling/tm/hf_quant_config.json`
- Model cards: every repo linked above and in the appendix (READMEs fetched raw, 21 Nov about 21:20)
- https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Mainline_Support/README.md and `HOW_TO_RUN.md`
- TM: https://thinkingmachines.ai/news/inkling-2-mini/, https://thinkingmachines.ai/news/, HF discussions #1–#23
- Tinker: https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/, https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/
- llama.cpp PR #32704 (merged 21 Nov 11:10, 690b87d88); issue #32768 (loop_share_cache request, 21 Nov 21:20)
- NInfer-all release 2026-11-21.4: https://github.com/iamwavecut/ninfer-all/releases/tag/2026-11-21.4
- EuroEval issues #2018, #2019, #2112 (github.com/EuroEval/EuroEval)
- https://artificialanalysis.ai/models/inkling-2-mini, https://artificialanalysis.ai/articles/inkling-2-mini,
  https://www.vals.ai/models/thinkingmachines_inkling-2-mini, https://github.com/adcostanza/benchmarks/tree/main/inkling2-mini-vs-qwen38-27b

---

## Appendix: every Inkling 2 Mini repo on HF as of 21 Nov 21:30 UTC (145)

Sources: HF search plus `base_model` filters. "Kind" is my keyword classification.

| Created (UTC) | Repo | Repo total GB | Kind | Library tag | Likes | Last commit (UTC) |
|---|---|---:|---|---|---:|---|
| 2026-11-20 13:09 | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 266.7 | GGUF |  | 573 | 2026-11-21 08:35 |
| 2026-11-20 13:33 | [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | 98.8 | GGUF |  | 29 | 2026-11-21 15:47 |
| 2026-11-20 20:40 | [nativ-community/Inkling-2-Mini-nvfp4](https://huggingface.co/nativ-community/Inkling-2-Mini-nvfp4) | 20.2 | MLX | mlx | 4 | 2026-11-20 20:45 |
| 2026-11-20 20:42 | [AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) | 295.2 | GGUF |  | 59 | 2026-11-21 17:29 |
| 2026-11-20 20:42 | [AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | 39.9 | refusal edit |  | 202 | 2026-11-21 17:57 |
| 2026-11-20 21:41 | [mlx-community/Inkling-2-Mini-4bit](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) | 17.3 | MLX | mlx | 17 | 2026-11-20 21:42 |
| 2026-11-20 21:44 | [IndrasMirror/Inkling-2-Mini-XQ-Uncensored](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) | 15.2 | refusal edit |  | 5 | 2026-11-21 20:54 |
| 2026-11-20 21:47 | [araysuter/Inkling-2-Mini-MLX-5bit](https://huggingface.co/araysuter/Inkling-2-Mini-MLX-5bit) | 20.7 | MLX | mlx | 0 | 2026-11-20 21:57 |
| 2026-11-20 21:54 | [pipenetwork/Inkling-2-Mini-MLX-4bit](https://huggingface.co/pipenetwork/Inkling-2-Mini-MLX-4bit) | 17.3 | MLX | mlx | 0 | 2026-11-20 21:55 |
| 2026-11-20 21:55 | [pipenetwork/Inkling-2-Mini-MLX-8bit](https://huggingface.co/pipenetwork/Inkling-2-Mini-MLX-8bit) | 18.1 | MLX | mlx | 1 | 2026-11-20 21:56 |
| 2026-11-20 21:56 | [pipenetwork/Inkling-2-Mini-MLX-bf16](https://huggingface.co/pipenetwork/Inkling-2-Mini-MLX-bf16) | 19.6 | MLX | mlx | 3 | 2026-11-20 21:56 |
| 2026-11-20 21:58 | [netprojects/Inkling-2-Mini-MLX-4-8bit](https://huggingface.co/netprojects/Inkling-2-Mini-MLX-4-8bit) | 20.2 | MLX | mlx | 1 | 2026-11-21 06:36 |
| 2026-11-20 21:59 | [araysuter/Inkling-2-Mini-MLX-4bit](https://huggingface.co/araysuter/Inkling-2-Mini-MLX-4bit) | 17.5 | MLX | mlx | 0 | 2026-11-20 22:07 |
| 2026-11-20 22:03 | [araysuter/Inkling-2-Mini-MLX-mixed-2bit](https://huggingface.co/araysuter/Inkling-2-Mini-MLX-mixed-2bit) | 13.3 | MLX | mlx | 1 | 2026-11-20 22:05 |
| 2026-11-20 22:19 | [lmstudio-community/Inkling-2-Mini-GGUF](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF) | 69.4 | GGUF |  | 4 | 2026-11-21 00:26 |
| 2026-11-20 22:25 | [netprojects/Inkling-2-Mini-MLX-3bit](https://huggingface.co/netprojects/Inkling-2-Mini-MLX-3bit) | 14.7 | MLX | mlx | 0 | 2026-11-21 06:38 |
| 2026-11-20 22:32 | [pgmharikrishnan/Inkling-2-Mini-MLX-Serve-4bit](https://huggingface.co/pgmharikrishnan/Inkling-2-Mini-MLX-Serve-4bit) | 15.4 | MLX | mlx-serve | 0 | 2026-11-21 14:00 |
| 2026-11-20 22:34 | [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) | 20.2 | refusal edit | transformers | 126 | 2026-11-21 05:47 |
| 2026-11-20 22:37 | [netprojects/Inkling-2-Mini-MLX-2.5bit](https://huggingface.co/netprojects/Inkling-2-Mini-MLX-2.5bit) | 11.5 | MLX | mlx | 1 | 2026-11-21 07:00 |
| 2026-11-20 22:47 | [netprojects/Inkling-2-Mini-MLX-4bit](https://huggingface.co/netprojects/Inkling-2-Mini-MLX-4bit) | 17.2 | MLX | mlx | 0 | 2026-11-21 06:38 |
| 2026-11-20 23:11 | [InterpreticAI/Inkling-2-Mini-GGUF](https://huggingface.co/InterpreticAI/Inkling-2-Mini-GGUF) | 18.1 | GGUF | gguf | 1 | 2026-11-20 23:11 |
| 2026-11-20 23:11 | [InterpreticAI/Inkling-2-Mini-IQ3_XXS-GGUF](https://huggingface.co/InterpreticAI/Inkling-2-Mini-IQ3_XXS-GGUF) | 12.4 | GGUF | gguf | 1 | 2026-11-20 23:14 |
| 2026-11-20 23:14 | [InterpreticAI/Inkling-2-Mini-MLX-4bit](https://huggingface.co/InterpreticAI/Inkling-2-Mini-MLX-4bit) | 17.3 | MLX | mlx | 0 | 2026-11-20 23:14 |
| 2026-11-20 23:29 | [hermitdave/Inkling-2-Mini-MLX-RCO-4.5bpw](https://huggingface.co/hermitdave/Inkling-2-Mini-MLX-RCO-4.5bpw) | 16.6 | MLX | mlx-lm | 0 | 2026-11-21 09:30 |
| 2026-11-20 23:35 | [hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw](https://huggingface.co/hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw) | 13.7 | MLX | mlx-lm | 0 | 2026-11-21 09:30 |
| 2026-11-21 00:05 | [nokkela-ai/Inkling-2-Mini](https://huggingface.co/nokkela-ai/Inkling-2-Mini) | 20.2 | mirror/copy | transformers | 0 | 2026-11-21 12:25 |
| 2026-11-21 00:21 | [JoaoZaokk/Inkling-2-Mini-Heretic-GGUF](https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic-GGUF) | 74.1 | refusal edit | gguf | 4 | 2026-11-21 07:22 |
| 2026-11-21 00:26 | [electroglyph/Inkling-2-Mini-uncensored](https://huggingface.co/electroglyph/Inkling-2-Mini-uncensored) | 52.8 | refusal edit | transformers | 3 | 2026-11-21 21:12 |
| 2026-11-21 00:26 | [electroglyph/Inkling-2-Mini-uncensored-LoRA](https://huggingface.co/electroglyph/Inkling-2-Mini-uncensored-LoRA) | 0.1 | refusal edit | transformers | 1 | 2026-11-21 07:19 |
| 2026-11-21 00:49 | [mlx-community/Inkling-2-Mini-oQ3e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp) | 13.7 | MLX | mlx | 0 | 2026-11-21 00:49 |
| 2026-11-21 00:49 | [mlx-community/Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp) | 16.9 | MLX | mlx | 20 | 2026-11-21 00:49 |
| 2026-11-21 00:53 | [mrsirg97-rgb/osmos-evo-inkling-mini](https://huggingface.co/mrsirg97-rgb/osmos-evo-inkling-mini) | 20.0 | other engine format |  | 0 | 2026-11-21 17:50 |
| 2026-11-21 00:58 | [husky8/Inkling-2-Mini-Fast-Browser-Use](https://huggingface.co/husky8/Inkling-2-Mini-Fast-Browser-Use) | 20.2 | fine-tune/adapter | transformers | 1 | 2026-11-21 09:46 |
| 2026-11-21 01:02 | [Harsha001/Inkling-2-Mini-ROCmFPX](https://huggingface.co/Harsha001/Inkling-2-Mini-ROCmFPX) | 42.4 | GGUF | gguf | 1 | 2026-11-21 04:26 |
| 2026-11-21 01:26 | [araysuter/Inkling-2-Mini-MLX-8bit](https://huggingface.co/araysuter/Inkling-2-Mini-MLX-8bit) | 30.1 | MLX | mlx | 0 | 2026-11-21 01:55 |
| 2026-11-21 01:30 | [IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF](https://huggingface.co/IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF) | 26.3 | GGUF | gguf | 11 | 2026-11-21 16:40 |
| 2026-11-21 01:37 | [IsValorum/Inkling-2-Mini-APEX-I-NanoPlus-V2.1-GGUF](https://huggingface.co/IsValorum/Inkling-2-Mini-APEX-I-NanoPlus-V2.1-GGUF) | 22.3 | GGUF | gguf | 4 | 2026-11-21 16:42 |
| 2026-11-21 01:40 | [mlx-community/Inkling-2-Mini-oQ2.5e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ2.5e-mtp) | 11.6 | MLX | mlx | 1 | 2026-11-21 01:41 |
| 2026-11-21 01:41 | [Xylolabs/Inkling-2-Mini-GGUF](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) | 41.5 | GGUF | gguf | 1 | 2026-11-21 19:58 |
| 2026-11-21 01:51 | [onemunanoyo/Inkling-2-Mini-Abliterated-GGUF](https://huggingface.co/onemunanoyo/Inkling-2-Mini-Abliterated-GGUF) | 66.9 | refusal edit |  | 2 | 2026-11-21 21:09 |
| 2026-11-21 01:57 | [nace-ai/Inkling-2-Mini-GGUF](https://huggingface.co/nace-ai/Inkling-2-Mini-GGUF) | 19.1 | GGUF | gguf | 0 | 2026-11-21 04:04 |
| 2026-11-21 02:46 | [nace-ai/Inkling-2-Mini-MLX-5.8bit](https://huggingface.co/nace-ai/Inkling-2-Mini-MLX-5.8bit) | 20.2 | MLX | mlx | 2 | 2026-11-21 03:22 |
| 2026-11-21 02:51 | [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine) | 20.2 | refusal edit | ingine | 1 | 2026-11-21 16:30 |
| 2026-11-21 02:59 | [JoaoZaokk/Inkling-2-Mini-Heretic](https://huggingface.co/JoaoZaokk/Inkling-2-Mini-Heretic) | 20.2 | refusal edit | safetensors | 0 | 2026-11-21 07:22 |
| 2026-11-21 03:46 | [WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3) | 16.5 | NInfer (.ninfer) | ninfer | 3 | 2026-11-21 12:16 |
| 2026-11-21 03:54 | [prithivMLmods/Inkling-2-Mini-GGUF](https://huggingface.co/prithivMLmods/Inkling-2-Mini-GGUF) | 263.3 | GGUF | transformers | 1 | 2026-11-21 10:36 |
| 2026-11-21 04:38 | [grant-ai/Inkling-2-Mini-EXL3-4bpw](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-4bpw) | 16.8 | EXL3 | mlx | 1 | 2026-11-21 07:46 |
| 2026-11-21 04:55 | [IsValorum/Inkling-2-Mini-Abliterated-BF16-GGUF](https://huggingface.co/IsValorum/Inkling-2-Mini-Abliterated-BF16-GGUF) | 52.6 | refusal edit | gguf | 3 | 2026-11-21 05:17 |
| 2026-11-21 04:57 | [baytizzel/Inkling-2-Mini-MLX-M5Pro-48gb](https://huggingface.co/baytizzel/Inkling-2-Mini-MLX-M5Pro-48gb) | 20.2 | MLX | mlx | 0 | 2026-11-21 15:25 |
| 2026-11-21 05:08 | [IsValorum/Inkling-2-Mini-Abliterated-APEX-I-MiniPlus-V2.1-GGUF](https://huggingface.co/IsValorum/Inkling-2-Mini-Abliterated-APEX-I-MiniPlus-V2.1-GGUF) | 26.3 | refusal edit | gguf | 13 | 2026-11-21 16:44 |
| 2026-11-21 05:16 | [IsValorum/Inkling-2-Mini-Abliterated-APEX-I-NanoPlus-V2.1-GGUF](https://huggingface.co/IsValorum/Inkling-2-Mini-Abliterated-APEX-I-NanoPlus-V2.1-GGUF) | 22.3 | refusal edit | gguf | 7 | 2026-11-21 16:45 |
| 2026-11-21 05:27 | [VisualInference/Inkling-2-Mini-MLX-3bit](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-3bit) | 13.5 | MLX | mlx | 0 | 2026-11-21 19:27 |
| 2026-11-21 05:28 | [VisualInference/Inkling-2-Mini-MLX-2bit](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-2bit) | 10.4 | MLX | mlx | 0 | 2026-11-21 19:27 |
| 2026-11-21 05:28 | [VisualInference/Inkling-2-Mini-MLX-4bit](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-4bit) | 16.5 | MLX | mlx | 0 | 2026-11-21 19:27 |
| 2026-11-21 05:45 | [bartowski/thinkingmachines_Inkling-2-Mini-GGUF](https://huggingface.co/bartowski/thinkingmachines_Inkling-2-Mini-GGUF) | 444.8 | GGUF |  | 8 | 2026-11-21 06:59 |
| 2026-11-21 05:47 | [OpenUncensored/Inkling-2-Mini-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) | 0.0 | refusal edit | peft | 3 | 2026-11-21 05:47 |
| 2026-11-21 05:47 | [rao-studios/Inkling-2-Mini](https://huggingface.co/rao-studios/Inkling-2-Mini) | 19.6 | mirror/copy | mlx | 0 | 2026-11-21 05:49 |
| 2026-11-21 05:49 | [loom-fun/unsloth-Inkling-2-Mini-loom](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom) | 0.0 | other engine format |  | 2 | 2026-11-21 13:56 |
| 2026-11-21 05:52 | [KookiesXy/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/KookiesXy/Inkling-2-Mini-Uncensored-GGUF) | 44.1 | refusal edit | gguf | 3 | 2026-11-21 06:33 |
| 2026-11-21 05:55 | [vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw](https://huggingface.co/vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw) | 10.8 | EXL3 | exllamav3 | 0 | 2026-11-21 14:12 |
| 2026-11-21 05:56 | [inferencerlabs/Inkling-Mini-MLX-Q9](https://huggingface.co/inferencerlabs/Inkling-Mini-MLX-Q9) | 18.5 | MLX | mlx | 1 | 2026-11-21 06:16 |
| 2026-11-21 06:11 | [inferencerlabs/Inkling-Mini-MLX](https://huggingface.co/inferencerlabs/Inkling-Mini-MLX) | 19.8 | MLX | mlx | 2 | 2026-11-21 06:27 |
| 2026-11-21 06:42 | [webmp3/Sakura-Inkling-2-Mini-GGUF](https://huggingface.co/webmp3/Sakura-Inkling-2-Mini-GGUF) | 61.9 | GGUF |  | 1 | 2026-11-21 06:55 |
| 2026-11-21 06:55 | [JMNI-Labs/Inkling-2-Mini-FLARE](https://huggingface.co/JMNI-Labs/Inkling-2-Mini-FLARE) | 0.0 | other engine format |  | 0 | 2026-11-21 20:11 |
| 2026-11-21 07:12 | [WarlaxZ/Inkling-2-Mini-NInfer-V100](https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100) | 23.9 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 07:15 |
| 2026-11-21 07:17 | [vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw](https://huggingface.co/vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw) | 15.1 | EXL3 | exllamav3 | 1 | 2026-11-21 14:12 |
| 2026-11-21 07:18 | [webmp3/Sakura-Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/webmp3/Sakura-Inkling-2-Mini-Uncensored-GGUF) | 61.9 | refusal edit |  | 1 | 2026-11-21 07:33 |
| 2026-11-21 07:20 | [yanauto/Inkling-2-Mini-heretic](https://huggingface.co/yanauto/Inkling-2-Mini-heretic) | 20.2 | refusal edit | transformers | 2 | 2026-11-21 07:54 |
| 2026-11-21 07:31 | [yanauto/Inkling-2-Mini-heretic-GGUF](https://huggingface.co/yanauto/Inkling-2-Mini-heretic-GGUF) | 98.3 | refusal edit |  | 1 | 2026-11-21 07:34 |
| 2026-11-21 07:38 | [jale/Inkling-2-Mini-GGUF](https://huggingface.co/jale/Inkling-2-Mini-GGUF) | 20.0 | GGUF |  | 0 | 2026-11-21 09:53 |
| 2026-11-21 07:50 | [moonbox-dev/Inkling-2-Mini-MLX](https://huggingface.co/moonbox-dev/Inkling-2-Mini-MLX) | 33.0 | MLX | mlx | 0 | 2026-11-21 08:30 |
| 2026-11-21 07:55 | [lyffseba/pingi-smo](https://huggingface.co/lyffseba/pingi-smo) | 0.0 | fine-tune/adapter |  | 0 | 2026-11-21 14:33 |
| 2026-11-21 07:55 | [mudler/Inkling-2-Mini-APEX-GGUF](https://huggingface.co/mudler/Inkling-2-Mini-APEX-GGUF) | 133.5 | GGUF |  | 6 | 2026-11-21 09:59 |
| 2026-11-21 07:55 | [yanauto/Inkling-2-Mini-heretic-full](https://huggingface.co/yanauto/Inkling-2-Mini-heretic-full) | 53.4 | refusal edit | transformers | 1 | 2026-11-21 08:02 |
| 2026-11-21 08:06 | [vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw](https://huggingface.co/vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw) | 8.6 | EXL3 | exllamav3 | 0 | 2026-11-21 14:12 |
| 2026-11-21 08:09 | [yanauto/Inkling-2-Mini-heretic-full-GGUF](https://huggingface.co/yanauto/Inkling-2-Mini-heretic-full-GGUF) | 98.3 | refusal edit |  | 1 | 2026-11-21 08:12 |
| 2026-11-21 08:13 | [lyffseba/pingi](https://huggingface.co/lyffseba/pingi) | 0.0 | fine-tune/adapter |  | 1 | 2026-11-21 14:33 |
| 2026-11-21 08:14 | [Abiray/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/Abiray/Inkling-2-Mini-Uncensored-GGUF) | 134.1 | refusal edit |  | 16 | 2026-11-21 10:40 |
| 2026-11-21 09:07 | [askthesultans/Inkling-2-Mini-GGUF](https://huggingface.co/askthesultans/Inkling-2-Mini-GGUF) | 45.3 | GGUF |  | 0 | 2026-11-21 10:06 |
| 2026-11-21 10:47 | [aday777/Inkling-2-Mini-Abliterated-NVFP4](https://huggingface.co/aday777/Inkling-2-Mini-Abliterated-NVFP4) | 20.2 | refusal edit | transformers | 1 | 2026-11-21 18:53 |
| 2026-11-21 11:27 | [Marti99/Inkling-2-Mini](https://huggingface.co/Marti99/Inkling-2-Mini) | 20.2 | mirror/copy | transformers | 0 | 2026-11-21 11:27 |
| 2026-11-21 11:28 | [Grawnch/Inkling-2-Mini-WV-SM120](https://huggingface.co/Grawnch/Inkling-2-Mini-WV-SM120) | 9.5 | NVFP4/AWQ/FP8 | safetensors | 0 | 2026-11-21 21:10 |
| 2026-11-21 11:29 | [WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-v3) | 13.7 | NInfer (.ninfer) | ninfer | 1 | 2026-11-21 12:14 |
| 2026-11-21 12:19 | [WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-v3) | 8.8 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 12:20 |
| 2026-11-21 12:20 | [WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-v3) | 10.1 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 12:21 |
| 2026-11-21 12:21 | [WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-v3) | 14.4 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 12:21 |
| 2026-11-21 12:29 | [a-gordo/Inkling-2-Mini-oQ8e](https://huggingface.co/a-gordo/Inkling-2-Mini-oQ8e) | 18.8 | MLX | mlx | 1 | 2026-11-21 12:42 |
| 2026-11-21 12:36 | [0xzknw/Inkling-2-Mini-EXL3-3.33bpw](https://huggingface.co/0xzknw/Inkling-2-Mini-EXL3-3.33bpw) | 14.8 | EXL3 |  | 0 | 2026-11-21 12:44 |
| 2026-11-21 12:48 | [shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB) | 5.4 | other engine format | trellis | 3 | 2026-11-21 20:15 |
| 2026-11-21 12:48 | [shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB) | 8.9 | other engine format | trellis | 4 | 2026-11-21 20:15 |
| 2026-11-21 12:48 | [shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter) | 0.5 | MLX | mlx | 1 | 2026-11-21 20:15 |
| 2026-11-21 12:59 | [Lewfkrad/Inkling-2-Mini-DSpark-sm120-vllm-patch](https://huggingface.co/Lewfkrad/Inkling-2-Mini-DSpark-sm120-vllm-patch) | 0.0 | drafter/patch |  | 1 | 2026-11-21 12:59 |
| 2026-11-21 13:14 | [WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3) | 23.7 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 13:16 |
| 2026-11-21 13:30 | [brandonmusic/Inkling2-mini-variable-looped-transformer-Flare](https://huggingface.co/brandonmusic/Inkling2-mini-variable-looped-transformer-Flare) | 0.0 | other engine format |  | 0 | 2026-11-21 20:15 |
| 2026-11-21 13:30 | [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | 19.7 | other engine format | basalt | 8 | 2026-11-21 13:32 |
| 2026-11-21 13:40 | [Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4) | 17.3 | NVFP4/AWQ/FP8 | transformers | 2 | 2026-11-21 18:32 |
| 2026-11-21 13:43 | [robcowart/Inkling-2-Mini-GGUF](https://huggingface.co/robcowart/Inkling-2-Mini-GGUF) | 69.3 | GGUF |  | 1 | 2026-11-21 15:43 |
| 2026-11-21 13:55 | [infosave/Inkling-2-Mini-cmf](https://huggingface.co/infosave/Inkling-2-Mini-cmf) | 14.7 | other engine format | cortiq | 2 | 2026-11-21 13:59 |
| 2026-11-21 14:40 | [TokenAI-zer/Inkling-2-Mini-Uncensored-oQ4-mtp](https://huggingface.co/TokenAI-zer/Inkling-2-Mini-Uncensored-oQ4-mtp) | 16.9 | refusal edit | mlx | 0 | 2026-11-21 14:41 |
| 2026-11-21 14:41 | [TokenAI-zer/Inkling-2-Mini-Uncensored-oQ6-mtp](https://huggingface.co/TokenAI-zer/Inkling-2-Mini-Uncensored-oQ6-mtp) | 17.9 | refusal edit | mlx | 0 | 2026-11-21 14:42 |
| 2026-11-21 14:42 | [TokenAI-zer/Inkling-2-Mini-Uncensored-oQ8-mtp](https://huggingface.co/TokenAI-zer/Inkling-2-Mini-Uncensored-oQ8-mtp) | 18.8 | refusal edit | mlx | 0 | 2026-11-21 14:43 |
| 2026-11-21 14:48 | [henry2745/Inkling-2-Mini-UD-Split](https://huggingface.co/henry2745/Inkling-2-Mini-UD-Split) | 16.9 | mirror/copy |  | 0 | 2026-11-21 14:56 |
| 2026-11-21 14:49 | [Enntity/Inkling-2-Mini-Spark-NVFP4](https://huggingface.co/Enntity/Inkling-2-Mini-Spark-NVFP4) | 2.9 | NVFP4/AWQ/FP8 | safetensors | 0 | 2026-11-21 14:50 |
| 2026-11-21 14:50 | [vanch007/Inkling-2-Mini-oQ6e-mtp](https://huggingface.co/vanch007/Inkling-2-Mini-oQ6e-mtp) | 17.9 | MLX | mlx | 0 | 2026-11-21 16:13 |
| 2026-11-21 15:50 | [sriharsha150/inkling-2-mini-vulkan](https://huggingface.co/sriharsha150/inkling-2-mini-vulkan) | 0.0 | other engine format |  | 0 | 2026-11-21 15:52 |
| 2026-11-21 15:52 | [nielsr/inkling-2-mini-url-agent-lora](https://huggingface.co/nielsr/inkling-2-mini-url-agent-lora) | 0.6 | fine-tune/adapter | transformers | 0 | 2026-11-21 17:25 |
| 2026-11-21 16:13 | [vanch007/Inkling-2-Mini-oQ8e-mtp](https://huggingface.co/vanch007/Inkling-2-Mini-oQ8e-mtp) | 0.0 | MLX |  | 0 | 2026-11-21 16:13 |
| 2026-11-21 16:15 | [red4ct3d/Inkling-2-Mini](https://huggingface.co/red4ct3d/Inkling-2-Mini) | 20.2 | mirror/copy | transformers | 0 | 2026-11-21 16:15 |
| 2026-11-21 16:30 | [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) | 20.2 | refusal edit | transformers | 13 | 2026-11-21 19:46 |
| 2026-11-21 16:33 | [Kujira/Inkling-2-Mini-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujira/Inkling-2-Mini-CHiPS-Abliterated-GGUF) | 9.0 | refusal edit | gguf | 0 | 2026-11-21 16:50 |
| 2026-11-21 16:44 | [g-oQ/Inkling-2-Mini-oQ8e](https://huggingface.co/g-oQ/Inkling-2-Mini-oQ8e) | 18.8 | MLX | mlx | 0 | 2026-11-21 16:46 |
| 2026-11-21 16:49 | [g-oQ/Inkling-2-Mini-oQ6e](https://huggingface.co/g-oQ/Inkling-2-Mini-oQ6e) | 17.9 | MLX | mlx | 0 | 2026-11-21 16:52 |
| 2026-11-21 16:51 | [kelsey1337/Inkling-2-Mini-heretic-GGUF](https://huggingface.co/kelsey1337/Inkling-2-Mini-heretic-GGUF) | 327.3 | refusal edit |  | 0 | 2026-11-21 17:49 |
| 2026-11-21 16:57 | [capyctl/Inkling-2-Mini-NVFP4-FP8](https://huggingface.co/capyctl/Inkling-2-Mini-NVFP4-FP8) | 19.5 | NVFP4/AWQ/FP8 | sglang | 0 | 2026-11-21 20:21 |
| 2026-11-21 16:57 | [g-oQ/Inkling-2-Mini-oQ2e](https://huggingface.co/g-oQ/Inkling-2-Mini-oQ2e) | 10.8 | MLX | mlx | 0 | 2026-11-21 16:59 |
| 2026-11-21 17:01 | [g-oQ/Inkling-2-Mini-oQ4e](https://huggingface.co/g-oQ/Inkling-2-Mini-oQ4e) | 16.9 | MLX | mlx | 0 | 2026-11-21 17:02 |
| 2026-11-21 17:27 | [nielsr/inkling-2-mini-url-agent-sft-merged](https://huggingface.co/nielsr/inkling-2-mini-url-agent-sft-merged) | 20.2 | fine-tune/adapter | transformers | 0 | 2026-11-21 17:28 |
| 2026-11-21 17:28 | [danyalmalik/Inkling-2-Mini-ONNX-WebGPU](https://huggingface.co/danyalmalik/Inkling-2-Mini-ONNX-WebGPU) | 18.9 | other engine format |  | 0 | 2026-11-21 17:32 |
| 2026-11-21 17:29 | [csrstka/Inkling-2-Mini-oQ4e-fp16](https://huggingface.co/csrstka/Inkling-2-Mini-oQ4e-fp16) | 17.5 | MLX | mlx | 0 | 2026-11-21 17:43 |
| 2026-11-21 17:39 | [MirrorNeuronLab/Inkling-2-Mini-GGUF](https://huggingface.co/MirrorNeuronLab/Inkling-2-Mini-GGUF) | 32.4 | GGUF | gguf | 0 | 2026-11-21 18:44 |
| 2026-11-21 17:43 | [csrstka/Inkling-2-Mini-oQ8e-fp16](https://huggingface.co/csrstka/Inkling-2-Mini-oQ8e-fp16) | 19.4 | MLX | mlx | 0 | 2026-11-21 17:44 |
| 2026-11-21 17:44 | [csrstka/Inkling-2-Mini-oQ6e-fp16](https://huggingface.co/csrstka/Inkling-2-Mini-oQ6e-fp16) | 18.5 | MLX | mlx | 0 | 2026-11-21 17:55 |
| 2026-11-21 17:48 | [Makdok/Inkling-2-Mini-AMD-GGUF](https://huggingface.co/Makdok/Inkling-2-Mini-AMD-GGUF) | 16.4 | GGUF |  | 0 | 2026-11-21 18:59 |
| 2026-11-21 17:55 | [csrstka/Inkling-2-Mini-oQ5e-fp16](https://huggingface.co/csrstka/Inkling-2-Mini-oQ5e-fp16) | 18.0 | MLX | mlx | 0 | 2026-11-21 18:05 |
| 2026-11-21 18:00 | [Charles810211/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/Charles810211/Inkling-2-Mini-Uncensored-GGUF) | 39.9 | refusal edit |  | 0 | 2026-11-21 18:00 |
| 2026-11-21 18:01 | [vaquero-labs/cabeza-mini-4bit](https://huggingface.co/vaquero-labs/cabeza-mini-4bit) | 17.3 | MLX | mlx | 0 | 2026-11-21 18:01 |
| 2026-11-21 18:05 | [nielsr/inkling-2-mini-url-agent-grpo-lora](https://huggingface.co/nielsr/inkling-2-mini-url-agent-grpo-lora) | 0.0 | fine-tune/adapter |  | 0 | 2026-11-21 18:05 |
| 2026-11-21 18:09 | [Feyd89/Inkling-2-Mini-NVFP4-capy-flash](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash) | 19.7 | NInfer (.ninfer) | ninfer | 0 | 2026-11-21 18:16 |
| 2026-11-21 18:22 | [ghost-actual/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/ghost-actual/Inkling-2-Mini-Uncensored-GGUF) | 18.1 | refusal edit |  | 0 | 2026-11-21 18:24 |
| 2026-11-21 18:28 | [nahcmon/Inkling-2-Mini-fast-GGUF](https://huggingface.co/nahcmon/Inkling-2-Mini-fast-GGUF) | 0.0 | GGUF |  | 2 | 2026-11-21 20:13 |
| 2026-11-21 18:48 | [bouroo/Inkling-2-Mini-MXFP4](https://huggingface.co/bouroo/Inkling-2-Mini-MXFP4) | 29.7 | GGUF | gguf | 0 | 2026-11-21 20:43 |
| 2026-11-21 18:54 | [nokeepai/Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | 165.9 | refusal edit | gguf | 11 | 2026-11-21 19:48 |
| 2026-11-21 19:00 | [shivrajgurjar/Inkling-2-Mini-E8-8GB](https://huggingface.co/shivrajgurjar/Inkling-2-Mini-E8-8GB) | 7.9 | other engine format | transformers | 0 | 2026-11-21 19:01 |
| 2026-11-21 19:49 | [carsenk/Inkling-2-Mini-ROGUE](https://huggingface.co/carsenk/Inkling-2-Mini-ROGUE) | 0.0 | refusal edit | transformers | 0 | 2026-11-21 21:05 |
| 2026-11-21 20:01 | [austindixson/Inkling-2-Mini-MLX-4bit](https://huggingface.co/austindixson/Inkling-2-Mini-MLX-4bit) | 15.4 | MLX | mlx | 0 | 2026-11-21 20:01 |
| 2026-11-21 20:01 | [wren6991/Inkling-2-Mini-Unbound-oQ4e](https://huggingface.co/wren6991/Inkling-2-Mini-Unbound-oQ4e) | 16.9 | refusal edit | mlx | 0 | 2026-11-21 20:11 |
| 2026-11-21 20:02 | [austindixson/Inkling-2-Mini-IQ4_NL-GGUF](https://huggingface.co/austindixson/Inkling-2-Mini-IQ4_NL-GGUF) | 15.1 | GGUF | gguf | 0 | 2026-11-21 20:04 |
| 2026-11-21 20:12 | [SHanded/AtomicChat-Inkling-2-Mini-Uncensored-IQ3_S-NInfer-v3](https://huggingface.co/SHanded/AtomicChat-Inkling-2-Mini-Uncensored-IQ3_S-NInfer-v3) | 0.0 | refusal edit | ninfer | 0 | 2026-11-21 20:19 |
| 2026-11-21 20:16 | [synthetic-minds/Inkling-2-Mini-Infall_TT-GGUF](https://huggingface.co/synthetic-minds/Inkling-2-Mini-Infall_TT-GGUF) | 161.0 | GGUF | transformers | 0 | 2026-11-21 21:10 |
| 2026-11-21 20:40 | [Interchained/Inkling-2-Mini-GGUF](https://huggingface.co/Interchained/Inkling-2-Mini-GGUF) | 136.4 | GGUF |  | 0 | 2026-11-21 20:43 |
| 2026-11-21 20:40 | [carsenk/Inkling-2-Mini-ROGUE-MLX-4bit](https://huggingface.co/carsenk/Inkling-2-Mini-ROGUE-MLX-4bit) | 0.0 | refusal edit | mlx | 0 | 2026-11-21 21:05 |
| 2026-11-21 20:45 | [carsenk/Inkling-2-Mini-ROGUE-GGUF](https://huggingface.co/carsenk/Inkling-2-Mini-ROGUE-GGUF) | 0.0 | refusal edit |  | 0 | 2026-11-21 21:05 |
| 2026-11-21 21:05 | [omegabaer/Inkling-2-Mini](https://huggingface.co/omegabaer/Inkling-2-Mini) | 20.2 | mirror/copy | transformers | 0 | 2026-11-21 21:05 |
| 2026-11-21 21:06 | [omegabaer/Inkling-2-Mini-GGUF](https://huggingface.co/omegabaer/Inkling-2-Mini-GGUF) | 266.7 | mirror/copy |  | 0 | 2026-11-21 21:06 |
| 2026-11-21 21:13 | [duckpage/inkling-2-mini-mls4](https://huggingface.co/duckpage/inkling-2-mini-mls4) | 0.0 | other engine format | malleus | 0 | 2026-11-21 21:15 |
