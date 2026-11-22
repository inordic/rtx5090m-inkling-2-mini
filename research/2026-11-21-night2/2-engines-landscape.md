# Inkling 2 Mini: engine landscape, night 2 (snapshot 21 Nov 2026, 21:15–22:00 UTC)

Follow-up to `../engines.md` (20 Nov, release day). Primary sources only: GitHub PRs, issues, releases and docs, HF repos and discussions. Every fact carries its date (UTC). **GUESS** marks my inference. Nothing was downloaded except one release manifest (Unsloth b12588 `llama-prebuilt-manifest.json`, JSON).

Our reference (from the brief and `production/inkling2-mini-ninfer.service`):
- **NInfer-all** build `395ce8b` + our patches (`NINFER_INKLING_KV_Q4=1` q4_0+Hadamard full-visit KV, `NINFER_INKLING_DECODE_SPLITS=128`), UD-IQ4_XS, `--spec none`, 736K in production:
  - decode 112–122 tok/s
  - prefill ~3,200 tok/s at 2K and 2,900 at 10K
  - a 968K prompt in 21 min (about 770 tok/s on average)
  - 1M context works
- **llama.cpp baseline:** Unsloth b12572 mix + #385/#386 + 5 own patches. Decode 80 tok/s, prefill 1,900 tok/s.

---

## 0. TL;DR

1. **Nothing published beats our setup on a 24 GB card.** The best published 24 GB result is a vLLM fork on an RTX 3090 (21 Nov 15:16). It decodes at 91 tok/s plain and 112–147 tok/s with DSpark, prefills at 2,500–2,700 tok/s, and is capped at 131K context. NInfer's own numbers on the same chip class as ours are the RTX PRO 4500 Blackwell (GB203, 896 GB/s, 200 W): 3,872 / 3,067 tok/s prefill and 125.5 tok/s decode (21 Nov). Our 3,200 / 2,900 and 112–122 sit right there, so **we are at NInfer's ceiling for this chip**.
2. **The one engine likely to beat it on our card is Basalt 0.5.5** (released 21 Nov 13:34 UTC; Blackwell-only, sm_120, Linux x64).
   - On a desktop RTX 5090 at 400 W:
     - plain decode 264 tok/s; NInfer gets 182 on a 575 W RTX 5090
     - prefill 14,100 tok/s at 2K and 8,900 at 128K; NInfer gets 8,367 at 2K
     - with DSpark: 347 tok/s on conversation, 628 on structured text, 296 on prose
   - fp8 KV, elastic KV with expert spill to RAM, and 1M context.
   - It uses the release's native NVFP4 experts with W4A4x2 (two-term FP4) prefill on the FP4 tensor cores.
   - Quality: KLD 0.00305 against a BF16-dequantized reference, so better weights than our IQ4_XS.
   - No 24 GB numbers have been published. **GUESS** for our laptop: about 150–180 tok/s plain decode and 5–7K tok/s prefill, if the experts stay on the card (below about 300K tokens of fp8 KV).
3. **Worth trying tonight, in order:**
   - (a) Basalt 0.5.5 A/B on our container.
   - (b) NInfer upstream PR #393 (`rk4v4`/`rk8v4` quantized full-visit KV) against our KV_Q4 patch, plus NInfer's default adaptive DSpark on the newest build.
   - (c) Optional: vLLM main (now merged) with the 3090 recipe, for ≤128K agent traffic.
4. **llama.cpp moved a lot today, but is still well behind NInfer.**
   - Upstream fixed the gibberish from Unsloth NVFP4 files (#32704, in b12613).
   - Chunked mask (#32752) and compact FA bias (#32740) are open.
   - A community fork with fused glue kernels gives +37% decode and 2–4× prefill (realugbun `inkling2-speed`).
   - Unsloth's next prebuilt (pr-set #398) moves to the upstream `inkling2_loop` path. No prebuilt with it yet.

---

## 1. Status per engine (21 Nov 2026 unless noted)

### 1.1 Upstream llama.cpp (ggml-org)

**Releases:**
- Latest tag **b12613** (published 21 Nov 19:40, commit `362ac929` of 11:46). Tags lag master by hours.
- **b12613 contains #32704.** b12608 does not (checked with the compare API).
- #32669 (build 12622, `19bc41dbb`) is in **no tag yet**; build master.

**Merged since #32694** (20 Nov 22:01, `29b52d39`, = b12600):

| PR | Merged | What |
|---|---|---|
| [#32704](https://github.com/ggml-org/llama.cpp/pull/32704) | 21 Nov 11:10 (`690b87d`) | `inkling2_loop` re-shares the loop slots after the scale pass. Without it, passes 2–3 of core layers 6–17 run the NVFP4 experts with no per-expert scale. "PPL for NVFP4 with scales (eg unsloth's) … 130.43 (should be 7.6531)". ggml-org quants are unaffected. |
| [#32669](https://github.com/ggml-org/llama.cpp/pull/32669) | 21 Nov 15:30 (`19bc41d`) | `.scale` tensors applied automatically in `build_moe_ffn` for all MoE models, plus "fix correctness" (558–589 cases that were wrong on master are now exact). |

**Open:**

| PR | Opened | What |
|---|---|---|
| [#32752](https://github.com/ggml-org/llama.cpp/pull/32752) (pcuenca) | 17:58 | Builds the mask in chunks with existing ops; mask only, no new op. RTX 6000 Ada, compute buffer: 32K ub512 3.28→1.28 GiB, 90K 8.69→3.19, 200K 19.13→6.88. pp1024@d16384 1103→1233. **tg64@d65536 55.8→56.0 tok/s** (decode unchanged). ddh0 (20:50): could load `-ub 1024 -c 65536` where 16K failed before. |
| [#32740](https://github.com/ggml-org/llama.cpp/pull/32740) (pwilkin) | 15:34 | "compact bias on the existing FLASH_ATTN_EXT" for CUDA/ROCm/Vulkan. An indexed bias table (`attn_rel_bias` [16,1024] → 1,025 bins) is passed to FA, so FA no longer falls back to a materialized non-FA route. Under review (am17an, 0cc4m, JohannesGaessler, IMbackK). Details in §3. |
| [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) | 13 Nov | Inkling 2 DSpark. Now **MERGEABLE**, updated 21:04, "let's merge this if there are no further issues" (pwilkin 13:50). Write-up of the differences: https://pwilkin.github.io/inkling-dspark.html. Gavinboley (20:50, RTX 5070 Ti, q4_0 KV incl. `-ctkd/-ctvd q4_0`): 71.6→90.9 tok/s (+27%), 51.1% acceptance. The draft allocates a full-ctx draft KV (~1.0 GiB at 128K). |
| [#32751](https://github.com/ggml-org/llama.cpp/pull/32751) | 21 Nov | Tensor split for inkling2. Multi-GPU only. |
| [#32763](https://github.com/ggml-org/llama.cpp/pull/32763) | 21 Nov | "pass reasoning_effort = none if supported". Fixes issue #32753 below. |
| [#32695](https://github.com/ggml-org/llama.cpp/pull/32695), [#32268](https://github.com/ggml-org/llama.cpp/pull/32268), [#32187](https://github.com/ggml-org/llama.cpp/pull/32187) | — | Still open (Unsloth layout, follow-ups). |

**Not upstream as of 21:30:**
- No banded op.
- No quantized-KV-aware Inkling FA. #32740's tile kernel is used with `-ctk q4_0` in community tests, so quantized KV + FA "works" there, but slowly.
- No vision fixes from #32268.

**Speed reports on upstream** (community, 21 Nov):
- RTX 5060 Ti 16 GB, UD-IQ1_S, pp512/tg128:
  - master: depth 0: 1096/64.6, 8K: 624/59.2, 32K: 350/50.7
  - master + #32740: depth 0: 1175/63.2, 8K: 915/57.4, 32K: 656/48.4
  - source: realugbun, 20:20
- RTX 5070 Ti, IQ4_XS `-ncmoe 3`, q4_0 KV, 33K prompt:
  - stock b12608: 301 tok/s prefill, 67.1 / 54.5 tok/s decode
  - #32740: 1,036 tok/s prefill, 58.4 / 47.4 tok/s decode
  - source: Gavinboley, 20:50
- RTX 3090, Unsloth `Mainline_Support` UD-Q4_K_XL, master `e6d624b9a`, 32K ctx: 52.5 tok/s decode, ~1,200 tok/s prefill. Source: HF unsloth disc. #7, Testererer, 19:37.
- Desktop RTX 5090, ggml-org IQ4_NL, b12600: "~200 t/s prefill", crash at 200K q8_0 ([#32707](https://github.com/ggml-org/llama.cpp/issues/32707), 20/21 Nov). On the same card the Unsloth b12588 prebuilt gives "2k t/s prefill, 80/s output" with DSpark (ForestJohnson, 03:15).
- RX 7900 XTX (ROCm), GodGMN fork [inkling-rdna3](https://github.com/GodGMN/llama.cpp/tree/inkling-rdna3) (18:09): 31.9→64 tok/s tg128, up to 393K ctx. AMD only.

### 1.2 Unsloth fork (unslothai/llama.cpp)

**Prebuilt [b12588-mix-c0c3de8](https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8)** (published **20 Nov 23:22**, still "Latest" at 21:20 on 21 Nov):
- The manifest **includes #385 `8825dc2` and #386 `523e465`**, plus #378, ggml-org#32218 `78d7794`, #389 (repinned `3b34f4f`) and #390 `8aa2f23`.
- So the prebuilt now equals our self-built b12572 mix, minus our 5 patches, on a newer base.
- Unsloth docs (fetched 21 Nov) recommend this build. A "Mainline_Support" folder holds `inkling2_loop`-layout files for mainline.

**pr-set [#398](https://github.com/unslothai/llama.cpp/pull/398)** (merged 21 Nov 12:02): "Inkling 2 on the inkling2_loop path, loads both GGUF layouts".
- Adds ggml-org#32704.
- Repins ggml-org#32218 @`8ea4363` (DSpark on the loop graph).
- Adds #395 (old looped `inkling2` layout loads as `inkling2_loop`), #396 and #397.
- Repins #385/#386 on b12600.
- Drops #389/#390.
- Checks: root vs loop-layout logits identical (KLD 0); vs the old implementation KLD 0.00055 (Q8_K_XL) and 0.00076 (Q4_K_XL); 1M compute buffer 9.4 GB; DSpark acceptance "within noise of b12588".
- **No prebuilt with #398 published yet** (21:20).

**Open Unsloth PRs** (21 Nov 11:31):
- [#396](https://github.com/unslothai/llama.cpp/pull/396): host weight views for later loop visits. "`--cpu-moe`, `-ngl 12` and `-ngl 0` no longer produce NaN logits". `-ngl`/`-ts` count 24 physical layers.
- [#397](https://github.com/unslothai/llama.cpp/pull/397): DSpark fuse weights F32 in quantize.
- [#395](https://github.com/unslothai/llama.cpp/pull/395): legacy layout loader.

**[#394](https://github.com/unslothai/llama.cpp/pull/394) "Dspark inkling fixes"** (jcsq6, 02:56, open):
- Chains only the requested draft rows (greedy).
- One LM-head product per step.
- First-max argmax scan instead of `common_sampler`.
- RTX 3090 Ti, temp 0, draft 2: 60.3 plain → 65.7 → **77.3** tok/s.

**Field reports on b12588:**
- RTX 5090, Q4_K_XL, 256K ctx, 20K prompt: 1,892 tok/s prefill, 73.4 tok/s decode. With DSpark: "worse", 31 tok/s on a short request (Jeff98, disc. #7, 10:22).
- RTX 4090 at 70% TDP, 80K ctx: 1,851 prefill / 61 decode at 18K. DSpark "+10% decode, but prefill is slower" (mpieck, 14:13).
- AIWintermuteAI (disc. #2, 17:45): "Compute buffers are blowing up if selecting quantized kv cache". This is #386's f16-only banded path. **Our `banded-qkv`/`banded-qload` patches fix exactly this; Unsloth does not have it.** Worth offering upstream (GUESS: welcome; Quidow asked for it on 20 Nov).

### 1.3 NInfer-all (iamwavecut/ninfer-all), our engine

- Inkling 2 Mini since [#385](https://github.com/iamwavecut/ninfer-all/pull/385) (21 Nov 03:45). Latest release **2026-11-21.4** (14:14).
- After our `395ce8b` (#388, 08:48):
  - #389: Q8_0 vision, APEX-I MiniPlus
  - #390: MXFP4→Q8_0, UD-IQ1_M/Q2_K_XL/Q3_K_XL
  - #391: BF16 experts, UD-Q8_K_XL
  - docs
  - **Nothing perf-relevant for UD-IQ4_XS** (GUESS from titles and diffs).
- **[PR #393](https://github.com/iamwavecut/ninfer-all/pull/393)** (volkermauel, 18:07, open, head `inkling2-quant-kv@f66e789`): `--kv-dtype rk8v4` / `rk4v4` for the 8 full-attention visits only.
  - rk8v4 = int8-G64 K + int4-G32 V; rk4v4 = Lloyd-Max 4-bit K + int4-G32 V.
  - Decoded in the attention tile loader. Rings, conv state and drafter stay F16.
  - KV 32 → ~11.7 KiB/token.
  - KL vs bf16: rk8v4 0.017 nats, rk4v4 0.015 nats; corpus NLL −0.22% / +0.08%.
  - RTX 5090: 8×131072 fits with rk4v4, 473.7 tok/s at 8 streams, within ±2.4% of bf16.
  - **This is the upstream equivalent of our `NINFER_INKLING_KV_Q4` patch.**
- Upstream doc ([docs/inkling2.md](https://github.com/iamwavecut/ninfer-all/blob/main/docs/inkling2.md), 21 Nov):
  - "Not built for this family: the quantized `--kv-dtype` formats … the shared paged KV pool, the disk tier and session slots."
  - DSpark is on by default for one request: 3 drafts, adaptive 1–3, draft floor 0.5.
  - RTX 3090, greedy: 1.14× essay, 1.41× Python, 1.26× document. At T=1.0: 0.99–1.05× essay, 1.24× Python.
  - **We run `--spec none`**. Re-test on our card (GUESS: +10–25% on code/agent output).
- **Same-chip anchor.** The NInfer table "Across cards" (21 Nov, release `e64a7089`/`b0b49ba6`, UD-IQ4_XS, F16 KV), NInfer / llama.cpp b12588, tok/s:

| Card | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10K |
|---|---:|---:|---:|---:|
| RTX 5090 (575 W) | 8,367 / 2,446 | 6,664 / 2,318 | 182.1 / 96.9 | 163.6 / 90.1 |
| RTX 4090 (450 W) | 5,847 / 2,665 | 4,537 / 2,307 | 140.1 / 75.0 | 125.3 / 71.0 |
| RTX PRO 4500 Blackwell (200 W) | 3,872 / 1,939 | 3,067 / 1,681 | 125.5 / 78.4 | 112.1 / 74.1 |
| RTX PRO 4500 Blackwell Server (165 W) | 3,228 / 1,742 | 2,568 / 1,512 | 112.4 / 71.1 | 100.6 / 67.3 |
| RTX 3090 (350 W) | 2,656 / 1,402 | 2,046 / 1,236 | 112.0 / 59.5 | 96.7 / 56.1 |
| RTX 5080, host experts | 4,044 / 1,607 | 3,238 / 1,377 | 116.5 / 41.3 | 104.1 / 48.2 |

- The RTX PRO 4500 Blackwell is GB203 with 896 GB/s (spec from memory, verify), the same silicon class and bandwidth as our RTX 5090 Laptop GPU. **Our 3,200 / 2,900 prefill and 112–122 decode match NInfer's 165–200 W rows.** NInfer is not leaving anything on the table that its own release delivers elsewhere.
- DSpark essay (NInfer, 21 Nov): RTX 5090 179.4 → 213.3 (1.19×, 1.71 tokens a round); PRO 4500 124.2 → 132.9 (1.07×); RTX 3090 110.6 → 125.7 (1.14×).
- Open NInfer issue [#392](https://github.com/iamwavecut/ninfer-all/issues/392) (18:06): no prefill throughput line for Inkling in the logs. Cosmetic. It shows "prefill 19.8k tok/s (98,763 tok)" in one 5 s window: prefix-image restore, GUESS.

### 1.4 Basalt (jesdga95/basalt): the new contender

- **[v0.5.5](https://github.com/jesdga95/basalt/releases/tag/v0.5.5)**, 21 Nov 13:34 UTC. Assets `basalt-v0.5.5-linux-x64.tar.gz` (69 MB) and a Windows zip.
- Pack: [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), `Inkling-2-Mini-NVFP4-q8.basalt`, 19.7 GB. Alternatively `tools/convert/convert.py --checkpoint DIR` from the official release.
- Platform ([docs/platforms.md](https://github.com/jesdga95/basalt/blob/main/docs/platforms.md)):
  - main card **sm_120 only**, so our GB203 qualifies
  - Linux x64, CUDA 13 runtime (cudart, cuBLAS) on the library path, driver R580+ (built with 13.0.2)
  - Python 3.10+ venv for the server
  - "an older 615 build made every reply loop endlessly … 615.71.09 fixed it" (#514). We are on 595.58 (CUDA 13.2), above R580; GUESS: fine, but watch for looping.
- Pack contents ([docs/models/inkling2.md](https://github.com/jesdga95/basalt/blob/main/docs/models/inkling2.md)):
  - Layers 0–19 experts: the release's NVFP4 **bit for bit**.
  - Layers 20–23: MXFP8 → Q8_0.
  - Attention and other projections: Q8_0. Head BF16, rounded to Q8_0 on load.
  - Token embedding BF16 in pinned RAM.
  - Vision 0.6 GB and DSpark drafter 0.6 GB.
  - On card: 1.10 GiB dense + 14.71 GiB experts + 0.48 GiB drafter.
- KV:
  - `--kv fp16` (default): 32 KiB/token.
  - `--kv fp8`: E4M3 with unit scale ("Keys are L2-clipped and values RMS-normed by construction"), 16 KiB/token, plus the drafter's full layer.
  - **No 4-bit KV.**
- Elastic KV:
  - When the asked context does not fit beside every expert, the least-routed experts (`data/profiles/inkling2-24x128.prof`) go to pinned RAM, "just enough".
  - Full-visit caches back their first 32,768 positions and grow on demand.
  - Experts come back to the card while the caches leave room.
  - "A short chat at `--max-context 1048576 --kv fp8` keeps every expert on the card."
- Prefill:
  - Chunks of up to 4,096 rows on the tensor cores.
  - NVFP4 experts on the FP4 block-scaled MMA with **each activation row as two FP4 terms** (~8-bit), "about 1.5 times as fast as through MMQ".
  - KLD of the two-term path 0.00264, vs 0.00407 for one-term W4A4 and 0.00252 for MMQ.
- Decode:
  - CUDA graphs per row count (≤16 rows) and PDL chaining.
  - NVFP4 experts with q8_1 activations; `native_down_sub8_kernel` for the 1,152-wide down.
- DSpark:
  - Up to 7 drafts.
  - Window picked by "expected tokens per millisecond" (`include/basalt/spec/draft_policy.hpp`).
  - `--suffix-draft` (context copy) +13% on a copy prompt.
- Speed, RTX 5090 at 400 W:
  - `basalt-bench -r 2`, drafting on: conversation **347**, struct **628**, prose **296** tok/s. Acceptance 68.0% / 97.5% / 50.7%.
  - llama.cpp 29b52d398 IQ4_NL on the same fixtures: 92.5–94.5.
  - Prompts at 2K / 16K / 32K / 128K: **14,100 / 13,300 / 12,200 / 8,900 tok/s**.
  - At `--max-context 1048576 --kv fp8`: **264 tok/s plain decode** on a short chat, **173 at 131K, 108 at 400K**; 400K prompt "about 4,110 tok/s"; needles at 131K and 400K found.
- Quality: mean KLD **0.00305**, top-1 97.76% (100 chunks) against the release with experts dequantized to BF16 (llama-perplexity). For scale, Unsloth gives UD-IQ4_XS KLD 0.0109 vs UD-Q8_K_XL, a different reference (not directly comparable).
- Limits: one card; `--parallel N` exists but is "Not measured"; no video.
  - Spilled RTX 5060 Ti 16 GB with ~740 experts in RAM: 53–67 tok/s.
  - [#527](https://github.com/jesdga95/basalt/issues/527) (17:33): 2× 5060 Ti only 20 tok/s, because multi-GPU is not implemented for Inkling.
  - #527 comment (20:30): asks for KV streaming, because the q8 KV fills a 16 GB card.
- **GUESS for our container** (24 GB, ~23.5 GiB usable):
  - ~16.3 GiB weights + ~1–1.5 GiB workspace leaves ~5.5 GiB of KV.
  - That is about 300K tokens at fp8 (~18 KiB/token with the drafter) with every expert on the card.
  - 736K–1M spills ~7–11 GiB of experts to RAM, and decode at that depth then depends on the laptop's PCIe link (unknown; Olares One).
  - Scaling NInfer's desktop-5090→PRO-4500 ratios (2.16× prefill, 1.45× decode) onto Basalt's 400 W numbers: **~5.5–7.5K tok/s prefill at 2K and ~150–180 tok/s plain decode**. That is ~1.4× our decode and ~2× our prefill, plus DSpark on top. Unverified.

### 1.5 PolyStrata (simplexai-labs/PolyStrata), `strata-poly` engine

- **[PR #200](https://github.com/simplexai-labs/PolyStrata/pull/200)** (okada-shogo, opened 21 Nov 11:03, updated 21:09, open, "experimental, one NVIDIA card"; back to draft for DSpark guesses and KV streaming).
- Features:
  - Reads ggml-org `inkling2_loop` (IQ4_NL, Q8_0) and Unsloth `inkling2` (UD-Q2_K_XL) files.
  - Relative bias and sinks **inside its own attention kernel, reading fp16 or q8_0 cache directly** (no score matrix).
  - Tensor-core (FP16 MMA) prompt attention.
  - Loop passes share one cached copy of each expert.
  - Batch slots (`--batch`/`"parallel"`).
  - `--window 4` context-lookup drafts.
  - Vision via llama.cpp mtmd.
- KV stays in VRAM (~17 KiB/token q8_0); KV streaming not wired, so "tested up to a 128K context".
- Speed:
  - **RTX 5080 16 GB** (GB203 desktop), every expert in VRAM, IQ4_NL: decode 101 tok/s; reads 2K / 32K / 128K at **3,040 / 3,231 / 2,610 tok/s**.
  - Same card, UD-Q2_K_XL: 131 tok/s and 3,472 / 3,658 / 2,920.
  - RTX 3090: 59 (IQ4_NL) / 68 (Q2_K_XL) tok/s.
  - A100 40 GB, UD-Q2_K_XL: 1M prompt in 29.7 min (589 tok/s), 17.8 tok/s decode after it, 27.7 GB VRAM; 512K: 927 tok/s, 29.5 tok/s.
  - Quality: 100 questions (GSM8K+MMLU-Pro) IQ4_NL 93, Q2_K_XL 89.
  - Note: the 128K prefill rate stays at 86% of the 2K rate on the 5080. That is very flat long-context attention.
- **[PR #202](https://github.com/simplexai-labs/PolyStrata/pull/202)** (20:35, open): `STRATA_PREFILL_NVFP4=w4a4x2`, the two-term FP4 activations on RTX 50 block-scaled FP4 MMA (credits Basalt's `src/prefill/moe_fp4.cu`).
  - RTX 5080 on PCIe 5.0, Xylolabs `Inkling-2-Mini-NVFP4-Q8_0.gguf`: 3,058 → 3,306 tok/s at 8K (+8.1%), 3,126 → 3,388 at 32K (+8.4%). On PCIe 4.0: +2.6–3.8%.
  - Kernel only: gate/up 1.68×, down 1.68× vs W4A8.
  - KL at 1.5K: W4A8 0.0110, w4a4x2 0.0068.
- GUESS: not better than NInfer on 24 GB for decode (5080 101 tok/s vs NInfer 5080-host 116.5). Its flat 128K prefill is the interesting part, and it is still capped at 128K–131K tested.

### 1.6 vLLM

- **[#69028](https://github.com/vllm-project/vllm/pull/69028) MERGED 21 Nov 16:19 UTC** (`ab18334`). Latest release still v0.34.0 (16 Nov). The recipe (fetched 21 Nov ~21:40) still says "Requires vLLM >= 0.35.0 (not released yet — nightly wheel)" and lists only b200/gb200/b300/gb300/dgx_spark_gb10.
- [#69021](https://github.com/vllm-project/vllm/pull/69021) merged 21 Nov 19:20: keeps the TMA `k_group_partials` router path on SM12x (64-wide N, 2 stages), 1.25–1.5× faster router GEMM on GB10.
- **[#69168](https://github.com/vllm-project/vllm/pull/69168)** (18:55, open), "Improve small M GEMM on 5090 (sm120)":
  - split-K for narrow outputs (short conv 7.1×)
  - batched loop-blend GEMM (5.1×)
  - fused qkv (1.2×)
  - **Desktop RTX 5090 e2e with DSpark 7 tokens, T=0, random 1024/1024:**
    - concurrency 1: ITL 10.70 → 9.89 ms, **322.7 → 347.6 tok/s**, acceptance length 3.53
    - concurrency 2: 357–379 → 424–459 tok/s
  - Command: `--max-model-len 64000 --max-num-seqs 2 --kv-cache-dtype fp8 --attention-backend FLASHINFER`.
- Other open PRs:
  - #69165: run on SM80/86/89
  - #69141: compressed-tensors experts W4A16/W4A8/W8A8
  - #69096: avoid `reshape_and_cache_flash` in the DSpark KV write
  - #69104: B200 tile-8 GEMM
  - #69167/#69169: Jetson Thor
- Issues:
  - [#69081](https://github.com/vllm-project/vllm/issues/69081): DSpark fails on SM120 in the `inkling-2-mini` docker image, because `reshape_and_cache_flash` is built for 10.0/10.3 only. Workaround gist by JoseCarlosGarcia95; patch repo [Steven0236/inkling2mini-sm120-speculator-fix](https://github.com/Steven0236/inkling2mini-sm120-speculator-fix). With the patch on RTX PRO 6000, 128K prompt: prose 318, Python 410 tok/s, "roughly 3x the drafter-off baseline" (TM HF disc. #9, 10:16).
  - naveline67 on #69028 (11:44): "fp8 KV cache size is only 11,975 tokens on 2x 5090". Unexplained.
- **24 GB data point:** [Hiutaky/vllm `ampere-port`](https://github.com/Hiutaky/vllm/blob/ampere-port/INKLING2-RTX3090.md) (TM HF disc. #20, 21 Nov 15:16). This is a fork of #69028 for an RTX 3090 with the native NVFP4/MXFP8 checkpoint:
  - **decode 91 plain / 112–147 tok/s with DSpark**
  - **prefill 2,500–2,700 up to 33K, 1,870 at 126K**
  - 131,072 ctx, KV pool 207K tokens at 8 seqs, 23.8/24 GB used
  - DSpark acceptance "about 20–29%"
  - Flags:
```
vllm serve /model --dtype bfloat16 --max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 256 \
  --gpu-memory-utilization 0.98 --kv-cache-memory=5153960755 --kv-cache-dtype fp8 --limit-mm-per-prompt.image=0 \
  --cpu-offload-gb 1 --cpu-offload-params embed_tokens --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config.method=dspark --speculative-config.num_speculative_tokens=7 \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
```
  - On sm_120 most of these changes are not needed: FP8 KV is native on SM89+, and PDL/TMA are fine. Only the VRAM squeeze (no vision, embed offload, explicit KV budget, ub 256) carries over. **GUESS: vLLM main nightly on our container gives ~128K max context, prefill ≈ ours, decode with DSpark possibly above ours on code/agent output. It cannot reach 512K–1M on 24 GB.**

### 1.7 SGLang

- [#51926](https://github.com/sgl-project/sglang/pull/51926) still **OPEN** (REVIEW_REQUIRED, BLOCKED; updated 21 Nov 18:26). The RTX 5090 (32 GB) cookbook recipe from 20 Nov is unchanged (65,536 ctx balanced, 32,768 DSpark).
- adcostanza (TM HF disc. #9, 17:53), RTX PRO 6000, stock image, cookbook rtx6000 recipe:
  - **231.3 tok/s with DSpark, 159.5 without** (ShareGPT chat, prefill included)
  - accept length 2.71 on chat, 2.27–2.38 at 20K–120K prompts
  - **FP8 KV fails with fa4** (`q.dtype bfloat16 != k.dtype float8_e4m3fn` during graph capture)
  - Data: https://github.com/adcostanza/benchmarks/tree/main/inkling2-mini-vs-qwen38-27b
- Issues:
  - [#51896](https://github.com/sgl-project/sglang/issues/51896): SM12x gates on GB10.
  - [#51102](https://github.com/sgl-project/sglang/issues/51102): `sigmoid_gate_topk_renorm` NaN when all selected sigmoid scores underflow; Inkling's router path on HIP / `SGLANG_OPT_USE_GATE_TOPK_JIT=0`.
- Not viable on 24 GB (GUESS: weights + MTP 20.2 GB, bf16 KV only with fa4).

### 1.8 Others

| Engine | Status (21 Nov) | Source |
|---|---|---|
| **TokenSpeed** | [#3682](https://github.com/lightseekorg/tokenspeed/pull/3682) "day 0 support for Inkling 2 Mini" **merged 21 Nov 19:09**. Validated on 4× MI350X: 467 tok/s/user at c=1, 35K needle passes. No consumer path. | PR body |
| **ik_llama.cpp** | [#2963](https://github.com/ikawrakow/ik_llama.cpp/issues/2963) (05:24): joelfarthing is writing Mini support (~1500 LoC), no PR yet. mb8565 has an Inkling-2-**Small** CPU port (bias through the iqk FA mask, x86 CPU only). Also a mainline `ggml_clamp` bug: with >1 thread it clamps 1 row in n_threads; mean KLD 1.6 → 0.0034 after the fix. | issue |
| **ExLlamaV3 / TabbyAPI / MLC-LLM** | No Inkling issues or PRs (GitHub search, 21 Nov ~21:30). | — |
| **TensorRT-LLM** | Inkling 2 **Small** only: [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) Modeling V2 family merged 19 Nov; #22625/#22626/#22628/#22722 open. Nothing for Mini, nothing consumer. | PRs |
| **Ollama** | MLX runner (Apple) has Mini: #19799 merged 20 Nov 19:33, #19806/#19808 (fused residual mixing on Metal) merged 21 Nov. CUDA/GGUF path is blocked until `LLAMA_CPP_VERSION` (pinned b12257) is bumped: [#19826](https://github.com/ollama/ollama/issues/19826) (21:08, tested b12613 + bartowski IQ4_XS on a 4060 Ti). Issues [#19818](https://github.com/ollama/ollama/issues/19818) and [#19819](https://github.com/ollama/ollama/issues/19819), see §4. | issues/PRs |
| **LM Studio** | Runs it: LM Studio 0.4.28, CUDA 12 llama.cpp runtime v2.80.1, lmstudio-community Q4_K_M. Bug [#2632](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2632) (20:38): "Unexpected empty grammar stack" with tools enabled; long system prompts hang the UI. | issue |
| **MLX** | mlx-lm [#2086](https://github.com/ml-explore/mlx-lm/pull/2086) still draft (updated 20:18). Community MLX-VLM wheel at nativ-community. | — |
| **cortiq (CMF, Rust)** | 0.9.11 runs Mini, text only, q4tp 14.69 GB. NVIDIA L4: 51.7 tok/s decode, 32K prompt in 111 s. | TM HF disc. #18 (14:01) |
| **realugbun/llama.cpp `inkling2-speed`** | Upstream master + 4 commits (21 Nov 14:40): depth states normalized once, glue op chains fused (`ggml-cuda/inkling2.cu`). Decode **+37–38%**, prefill 2.0–4.1× on RTX 5060 Ti; V100 decode +59–68%, prefill 1.6–4.9× to 128K. KLD vs upstream within the noise floor. RTX 5070 Ti AD-IQ3_S full GPU: **99.3 tok/s** decode (Gavinboley). Not upstream; author plans PRs. | [README](https://github.com/realugbun/llama.cpp/tree/inkling2-speed), #32740 comments |
| **Unsloth Studio/Desktop** | "updated … with less memory usage and more speed" (danielhanchen, 21 Nov 00:36). Desktop RTX 5090 + Q4_K_XL: auto-fit caps 131K → 77,312 tokens. | HF disc. #2 |

---

## 2. Published speed numbers on 16–48 GB consumer cards (all 21 Nov 2026)

| Card (VRAM) | Engine / build | Weights | Prefill tok/s | Decode tok/s | Max ctx / notes | Source |
|---|---|---|---|---|---|---|
| **RTX 5090 desktop 32 GB, 400 W** | **Basalt 0.5.5** | NVFP4 pack | 14,100 @2K, 13,300 @16K, 12,200 @32K, 8,900 @128K, ~4,110 avg @400K | **264 plain**; 173 @131K, 108 @400K; DSpark 347 conv / 628 struct / 296 prose | 1M fp8 | Basalt docs |
| RTX 5090 32 GB, 575 W | NInfer-all | UD-IQ4_XS | 8,367 @2K, 6,664 @10K | 182.1; 163.6 @10K; DSpark essay 213.3 | — | NInfer docs |
| RTX 5090 32 GB | vLLM #69028 + #69168 | native | — | **347.6 at c=1 with DSpark 7, T=0, random prompts**, acceptance 3.53 | 64K, fp8 KV | vLLM #69168 |
| RTX 5090 32 GB | llama.cpp Unsloth b12588 | UD-Q4_K_XL | 1,892 @20K | 73.4 (DSpark worse) | 256K | HF disc. #7 |
| RTX PRO 6000 96 GB | SGLang image (cookbook) | native | — | 159.5 plain, 231.3 DSpark (chat, e2e) | bf16 KV | TM disc. #9 |
| RTX PRO 6000 96 GB | vLLM image + sm120 fix | native | — | 318 prose / 410 code with DSpark at a 128K prompt | — | TM disc. #9 |
| RTX 4090 24 GB | NInfer-all | UD-IQ4_XS | 5,847 @2K, 4,537 @10K | 140.1; essay DSpark 159.2 | — | NInfer docs |
| RTX 4090 24 GB, 70% TDP | llama.cpp b12588 | UD-Q4_K_XL | 1,851 @18K | 61 | 80K | HF disc. #7 |
| **RTX 3090 24 GB** | **vLLM ampere-port** | native NVFP4/MXFP8 | 2,500–2,700 ≤33K, 1,870 @126K | **91 plain, 112–147 DSpark** | **131K**, fp8 KV, no vision | TM disc. #20 |
| RTX 3090 24 GB | NInfer-all | UD-IQ4_XS | 2,656 @2K | 112.0; DSpark essay 125.7 | — | NInfer docs |
| RTX 3090 24 GB | PolyStrata #200 | Q2_K_XL fp16 KV | 1,761 @2K, 1,774 @32K, 1,383 @128K | 68 | 128K | PR #200 |
| RTX 3090 24 GB | llama.cpp master | UD-Q4_K_XL (mainline layout) | ~1,200 | 52.5 | 32K | HF disc. #7 |
| RTX 3090 Ti 24 GB | llama.cpp + Unsloth #394 | — | — | 60.3 plain → 77.3 DSpark (draft 2, T=0) | — | Unsloth #394 |
| RTX PRO 4500 Blackwell 32 GB (GB203, same class as ours) | NInfer-all | UD-IQ4_XS | 3,872 @2K, 3,067 @10K | 125.5; DSpark essay 132.9 | — | NInfer docs |
| RTX 5080 16 GB | PolyStrata #200 | IQ4_NL q8_0 KV | 3,040 @2K, 3,231 @32K, 2,610 @128K | 101 | 128K | PR #200 |
| RTX 5080 16 GB | PolyStrata #202 w4a4x2 | NVFP4-Q8_0 | 3,306 @8K, 3,388 @32K | — | — | PR #202 |
| RTX 5070 Ti 16 GB | llama.cpp realugbun fork | AD-IQ3_S | — | 99.3 | 32K | #32740 comment |
| RTX 5070 Ti 16 GB | llama.cpp + #32218 DSpark | AD-IQ3_S q4_0 KV | — | 71.6 → 90.9 | 32K | #32218 comment |
| RTX 5060 Ti 16 GB | Basalt spill (~740 experts in RAM) | NVFP4 pack | — | 53–67 | — | Basalt docs |

**Nobody has published RTX 5090 Laptop numbers.**

---

## 3. Things other engines do that we don't (yet)

1. **W4A4x2 NVFP4 prefill** (Basalt; PolyStrata #202). Two FP4 terms per activation row, run on `mma.sync … kind::mxf4nvf4.block_scale`. Basalt: ~1.5× vs MMQ on the expert products; KLD 0.00264 vs MMQ 0.00252. PolyStrata: +8% end-to-end prefill on a 5080. NInfer runs prompt chunks on "integer matrix kernels" (docs), so **this is a portable prefill gain for NInfer** (GUESS +10–30% prefill on our card). The Basalt kernel is MIT, and PolyStrata's port keeps ggml `block_nvfp4` layout.
2. **Native-NVFP4 decode with graphs per row count + PDL chaining** (Basalt). Basalt's plain decode is 1.45× NInfer's on a desktop 5090 (264 vs 182). The gap is largest where launch overhead dominates (48 visits × many small kernels). realugbun found "5600 glue kernels" in llama.cpp's graph; vLLM #69168 shows that small-M GEMMs (short conv N=32, loop blend) are 5–7× slower when done naively. GUESS: NInfer's remaining gap is the same small-op/launch tail.
3. **Better DSpark use.**
   - Basalt: up to 7 drafts, a policy by expected tokens/ms, suffix drafts. Acceptance 68% conversation, 97.5% struct.
   - vLLM: 7 drafts, probabilistic draft sampling, acceptance length 3.5 at T=0.
   - NInfer: max 3 drafts, adaptive, floor 0.5, "1.46–2.68 tokens a round".
   - llama.cpp: 3 drafts, 51–57%.
   - Unsloth #394 trims the unused draft rows.
   - **On our card DSpark lost in llama.cpp and is off in NInfer.** Basalt and vLLM show that 7-wide verification pays when one verify step costs about 2 plain steps (vLLM: ITL 10.7 ms for a verify of 8 on a desktop 5090).
4. **Quantized KV with measured long-context quality.**
   - NInfer #393 rk4v4: 0.015 nats, Lloyd-Max keys, no Hadamard.
   - Basalt fp8 E4M3 unit scale.
   - PolyStrata q8_0 in-kernel.
   - vLLM fp8. SGLang fp8 broken with fa4.
   - **Only we (and #393) do 4-bit KV.** No engine has published needle/long-context quality for 4-bit KV beyond NLL/KL on short corpora; Basalt has needles at 131K/400K with fp8.
5. **Elastic KV + expert spill for 1M** (Basalt): KV grows on demand and the least-routed experts move to pinned RAM only when needed. NInfer has expert residency host/disk and host prefix images, but no paged KV pool for Inkling ("Not built … the shared paged KV pool"). **No engine does sparse attention for Inkling** (none found).
6. **Multi-request batching:**
   - NInfer up to 8 concurrent; rk4v4 8×131K on a 5090 at 473.7 tok/s aggregate.
   - vLLM ampere-port: 8 seqs with a 207K pool on 24 GB.
   - PolyStrata batch slots: 2070S 4 chats 51 tok/s total.
   - Basalt `--parallel` unmeasured.
7. **Fused attention bias kernels in llama.cpp.**
   - #32740 compact indexed bias in FA, tile kernel only.
   - realugbun: the indexed bias in the MMA kernel gives 8K prefill 1300 → 1527 and 32K 838 → 1149.
   - Our banded + quantized-KV patches are ahead of upstream and Unsloth on memory. realugbun's fused glue ops (+37% decode) are something our llama.cpp baseline lacks; irrelevant if we stay on NInfer.

---

## 4. Reported correctness problems (all 21 Nov unless noted)

**Loop passes / expert scales:**
- **Unsloth NVFP4 files on mainline**: passes 2–3 ran without per-expert scales, giving PPL 130 instead of 7.65 ("gibberish", HF unsloth disc. #8). Fixed by #32704 (11:10, in b12613). Unsloth's prebuilt never had this.
- PolyStrata #200 found the same thing independently.
- Generic `.scale` correctness fixed in #32669 (15:30; build 12622, no tag yet).

**Loop layers with host-resident weights (CPU MoE offload):**
- [#32710](https://github.com/ggml-org/llama.cpp/issues/32710): PPL **NaN on CUDA** with `-ncmoe`/`--cpu-moe`/`-ngl 0` on `inkling2_loop`, at b12600, master and +#32704.
- Mumtasim: RTX 5070 Ti, a **~7.4K-token prompt → "GGGG…"** with `-ot` experts on CPU, and the process stays broken afterwards. 6.3K was fine.
- [#32755](https://github.com/ggml-org/llama.cpp/issues/32755) (HIP): garbage once the prompt is ~4–6K when **loop-layer** experts (6–17) are on the CPU. Workaround: offload only non-loop layers: `-ot 'blk\.([0-5]|1[8-9]|2[0-3])\.ffn_.*_exps=CPU'`.
- Fix candidate: Unsloth [#396](https://github.com/unslothai/llama.cpp/pull/396) (host weight views per visit).
- **Relevance:** only if anything of ours offloads experts in llama.cpp. NInfer's host residency is a different code path, but run a long-prompt test if we ever use `--expert-residency host`.

**Loop × cache:**
- [#32744](https://github.com/ggml-org/llama.cpp/issues/32744): the llama.cpp MoE cache stores each looped expert 3×, a perf issue (L4: 15.6 → 25.8 tok/s with dedup).
- [#32718](https://github.com/ggml-org/llama.cpp/issues/32718): multi-GPU placement.

**Relative-position bias:**
- llama.cpp materializes `{n_head, n_kv, n_tokens}` F32 via get_rows, "~2 × n_head × ub × n_kv × 4 B" (edwardyoon, #32694, 00:04). That is a memory problem, not a correctness one.
- **Kernel trap** (realugbun, #32740, 20:20): CUDA vec and MMA FA kernels "take the `bias` argument but ignore it (`GGML_UNUSED(bias)`)". With GQA ratio 3 the MMA dispatcher picks `ncols2 = 4`, which "is wrong because the bias is per Q head, so `ncols2` must be forced to 1".
- **Check our banded-qload kernel's GQA grouping against this** (our KLD tests passed, so GUESS: fine).
- Ollama MLX [#19819](https://github.com/ollama/ollama/issues/19819): the dense `heads × tile × span` bias per 256-query tile isn't ordered, so peak memory grows linearly (42 GiB at 72K) and the prefix cache is evicted past ~64K. Fix: chain tiles and shrink the tile size.

**Batch-split dependence:**
- Ollama [#19818](https://github.com/ollama/ollama/issues/19818): "routed low-precision experts can choose differently depending on the prefill batch width". Ollama therefore only restores prefixes at batch-aligned offsets (multiples of 2048).
- Relevant to our KV/prefix reuse expectations: warm ≠ cold bitwise. Unsloth #392 also notes "within batch-layout noise".

**Long context, other engines:**
- jbornschein (#32694, 01:08, Vulkan/Strix Halo): `GGML_ASSERT(tensor not allocated)` in `state_seq_get_data` when saving a slot to the prompt cache at **1M ctx, `--parallel 4`**. Not at ≤512K.
- jkrauss82 (HF disc. #2, 09:50): with `-np 5 -c 131072` each slot gets 26,368 tokens. This is a configuration trap (no `-kvu`), not a bug.
- #32707: crashes at 200K q8_0 on a desktop 5090 with ggml-org IQ4_NL (b12600, dense bias).

**Log-scaled queries:** no correctness reports found in any engine.

**Drafting:**
- Unsloth b12588 `--spec-draft-p-min` > 0 → "DSpark draft has no confidence head" (HF disc. #10, 18:49), working as designed.
- vLLM image: DSpark on SM120 fails (#69081), a build-arch problem.
- SGLang: fp8 KV + fa4 fails during graph capture.

**Server/template:**
- [#32753](https://github.com/ggml-org/llama.cpp/issues/32753): llama-server `reasoning_effort: "none"` renders the template's default **0.9**. `/props` lists levels without `none`/`xhigh`. Fix in #32763 (open). Workaround: `chat_template_kwargs: {"reasoning_effort": "none"}`.
- [#32745](https://github.com/ggml-org/llama.cpp/issues/32745): a raw `grammar` gives empty content. Maintainer: working as intended; use `response_format` json_schema.
- LM Studio #2632: tools → "Unexpected empty grammar stack".
- Model behaviour (TM HF discussions, 21 Nov):
  - #7 stuck repeating "actually let me act"
  - #21 plans an `ask_user` call, then ends the turn without it
  - #16 "over-writing" Bash commands

**Driver:** Basalt #514: a Linux driver 615 build looped every reply (fixed in 615.71.09).

---

## 5. What to try tonight on our container (my ranking, GUESS-driven)

1. **Basalt 0.5.5 A/B** (biggest expected win).
   - Linux archive 69 MB plus a CUDA 13 runtime (cudart, cuBLAS) and a Python venv.
   - Pack: HF `jesdga/Inkling-2-Mini-Basalt` (19.7 GB), or convert from `thinkingmachines/Inkling-2-Mini` (19.5 + 0.64 GB) if already on disk.
   - Runs:
     - `basalt-bench -r 2` (prefill 2K/16K/32K/128K, decode with and without drafting: `--spec 1` turns DSpark off)
     - `--max-context` 262144 and 1048576 with `--kv fp8`
     - our needle set at 128K / 400K / 968K
     - KLD vs our UD-Q8_K_XL reference corpus
   - Watch:
     - pinned-memory limits in the LXC (`LimitMEMLOCK=infinity`)
     - the GPU shared with the other containers: stop the other engines first
     - expert-spill decode speed beyond ~300K
     - fp8 KV long-context quality (unit-scale E4M3)
     - Basalt has no 4-bit KV, so 736K+ means spilled experts
2. **NInfer #393 (`rk4v4`, `rk8v4`) vs our `NINFER_INKLING_KV_Q4`.** Same corpus KLD and needles at 512K/736K. If equal, drop our patch and track upstream. Note that #393 rk4v4 has no Hadamard; ours does.
3. **NInfer DSpark on our card** with the upstream defaults (adaptive 1–3, floor 0.5) on agent/code traffic at T=1.0. We run `--spec none`. NInfer measured 1.07× (PRO 4500) to 1.19× (5090) on essays, more on code. Also try `--lookup-ngram 3` for agent edits.
4. **vLLM main nightly** (has #69028 + #69021; optionally cherry-pick #69168) with the 3090 VRAM recipe: no vision, `--cpu-offload-params embed_tokens`, fp8 KV, `--kv-cache-memory` ≈ 5 GB, `--max-num-batched-tokens 256`, DSpark 7. Only for ≤128K, and only if Basalt fails. Expect a docker sm_120 DSpark issue (#69081) unless the wheel has sm_120 kernels.
5. **Ideas to port into NInfer** (later, not tonight): W4A4x2 NVFP4 prefill (Basalt/PolyStrata #202); 7-wide DSpark with a tokens/ms policy; vLLM #69168-style split-K for N=32 short conv and a batched loop-blend.
6. **llama.cpp baseline only:** realugbun's `inkling2-speed` fusions (+37% decode) and #32218 DSpark merge. Low priority given NInfer and Basalt.

---

## 6. Sources (all accessed 21 Nov 2026, 21:15–22:00 UTC)

- llama.cpp:
  - PRs: [#32694](https://github.com/ggml-org/llama.cpp/pull/32694) (comments), [#32704](https://github.com/ggml-org/llama.cpp/pull/32704), [#32669](https://github.com/ggml-org/llama.cpp/pull/32669), [#32752](https://github.com/ggml-org/llama.cpp/pull/32752), [#32740](https://github.com/ggml-org/llama.cpp/pull/32740), [#32218](https://github.com/ggml-org/llama.cpp/pull/32218), [#32751](https://github.com/ggml-org/llama.cpp/pull/32751), [#32763](https://github.com/ggml-org/llama.cpp/pull/32763)
  - issues: [#32710](https://github.com/ggml-org/llama.cpp/issues/32710), [#32707](https://github.com/ggml-org/llama.cpp/issues/32707), [#32755](https://github.com/ggml-org/llama.cpp/issues/32755), [#32744](https://github.com/ggml-org/llama.cpp/issues/32744), [#32753](https://github.com/ggml-org/llama.cpp/issues/32753), [#32745](https://github.com/ggml-org/llama.cpp/issues/32745), [#32718](https://github.com/ggml-org/llama.cpp/issues/32718)
  - releases: https://github.com/ggml-org/llama.cpp/releases (b12613)
- Forks: https://github.com/realugbun/llama.cpp/tree/inkling2-speed · https://github.com/GodGMN/llama.cpp/tree/inkling-rdna3
- Unsloth:
  - release https://github.com/unslothai/llama.cpp/releases/tag/b12588-mix-c0c3de8 (+ `llama-prebuilt-manifest.json`)
  - PRs [#398](https://github.com/unslothai/llama.cpp/pull/398), [#394](https://github.com/unslothai/llama.cpp/pull/394), [#395](https://github.com/unslothai/llama.cpp/pull/395), [#396](https://github.com/unslothai/llama.cpp/pull/396), [#397](https://github.com/unslothai/llama.cpp/pull/397)
  - docs https://unsloth.ai/docs/models/inkling-2-mini
  - HF https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions (#2, #7, #8, #9, #10)
- NInfer-all: https://github.com/iamwavecut/ninfer-all (docs/inkling2.md, [PR #393](https://github.com/iamwavecut/ninfer-all/pull/393), [issue #392](https://github.com/iamwavecut/ninfer-all/issues/392), release 2026-11-21.4)
- Basalt:
  - https://github.com/jesdga95/basalt ([v0.5.5](https://github.com/jesdga95/basalt/releases/tag/v0.5.5), docs/models/inkling2.md, docs/precision/inkling2.md, docs/platforms.md, issues [#518](https://github.com/jesdga95/basalt/issues/518), [#527](https://github.com/jesdga95/basalt/issues/527))
  - https://huggingface.co/jesdga/Inkling-2-Mini-Basalt
- PolyStrata: [PR #200](https://github.com/simplexai-labs/PolyStrata/pull/200), [PR #202](https://github.com/simplexai-labs/PolyStrata/pull/202)
- vLLM:
  - PRs [#69028](https://github.com/vllm-project/vllm/pull/69028), [#69021](https://github.com/vllm-project/vllm/pull/69021), [#69168](https://github.com/vllm-project/vllm/pull/69168)
  - issues [#69081](https://github.com/vllm-project/vllm/issues/69081), [#69156](https://github.com/vllm-project/vllm/issues/69156)
  - recipe https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini.md
  - fork https://github.com/Hiutaky/vllm/blob/ampere-port/INKLING2-RTX3090.md
  - fix https://github.com/Steven0236/inkling2mini-sm120-speculator-fix
- SGLang: [PR #51926](https://github.com/sgl-project/sglang/pull/51926), [#51896](https://github.com/sgl-project/sglang/issues/51896), [#51102](https://github.com/sgl-project/sglang/issues/51102)
- TokenSpeed: [PR #3682](https://github.com/lightseekorg/tokenspeed/pull/3682)
- ik_llama.cpp: [#2963](https://github.com/ikawrakow/ik_llama.cpp/issues/2963)
- TensorRT-LLM: [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627)
- Ollama: [#19826](https://github.com/ollama/ollama/issues/19826), [#19818](https://github.com/ollama/ollama/issues/19818), [#19819](https://github.com/ollama/ollama/issues/19819), PRs #19799/#19806/#19808
- LM Studio: [#2632](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2632)
- MLX: [mlx-lm #2086](https://github.com/ml-explore/mlx-lm/pull/2086)
- TM HF discussions: https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions (#9 sm_120 DSpark, #18 cortiq, #20 RTX 3090 vLLM port)
- Quant repos: https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF, https://huggingface.co/IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF, https://huggingface.co/bartowski/thinkingmachines_Inkling-2-Mini-GGUF
