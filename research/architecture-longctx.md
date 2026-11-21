# Inkling 2 Mini: architecture, KV memory, long context and quality

Research notes, written 20 Nov 2026 around 23:00 UTC, on release day. Sources are cited inline. **GUESS** marks my own
inference or estimate. Everything else comes from code, config or a cited page. Speed and engine builds are another
researcher's job, so they appear here only where they affect memory or quality.

Target: one RTX 5090 Laptop (24 GB, sm_120), llama.cpp (Unsloth fork) first, vLLM maybe.

---

## 0. TL;DR (the numbers that matter)

- **Each loop pass keeps its own KV.** This holds in the reference code and in every engine. The cache has **48 slots
  (one per layer visit): 8 global and 40 sliding-window.** Global slots are visits 5, 11, 17, 23, 29, 35, 41 and 47
  (layer 5, layers 11 and 17 in each of the 3 passes, and layer 23).
- **Exact global KV per token in llama.cpp:** 8 slots × 8 KV heads × 128 × 2 (K, V) = 16,384 elements per token.
  - f16/bf16: **32,768 B (32 KiB)**
  - q8_0: **17,408 B (17 KiB)**
  - q5_1: 12,288 B
  - q4_0: **9,216 B (9 KiB)**
  - Your estimate was right. One small correction: q8_0 is 17 KiB, not 16, because of the block overhead (34/32).
- **Fixed costs on top of that:**
  - SWA ring: 40 slots × 4 KiB per cell × (1024 + ubatch, padded to 256). That is **240 MiB at f16 with -ub 512**
    and 480 MiB at -ub 2048.
  - Conv state: 3.7 MiB per sequence.
  - DSpark drafter, if used: **+4 KiB per token at f16** (1 global layer), +0.4 GB of weights.
- **Global KV at f16 / q8_0 / q4_0:**
  - 256K: 8.0 / 4.25 / 2.25 GiB
  - 512K (524,288): **16.0 / 8.5 / 4.5 GiB**
  - 1M: **32 / 17 / 9 GiB**
- **The real limit is the compute buffer, not the KV.**
  - Upstream and the current Unsloth prebuilds (b12568/b12572-mix) build a dense relative-bias mask of
    n_ctx × ubatch × 24 heads. Measured at about **208 B × n_ctx × n_ubatch**: 26 GiB at 262K/-ub 512 and 6.9 GiB
    at -ub 128 (user report).
  - Unsloth PR #386 (banded flash attention) removes it, but **only for F16/BF16/F32 KV**. A quantized KV cache
    falls back to the dense path, and so do -np > 1 and ubatches of 32 tokens or fewer.
  - Neither prebuild contains #385 or #386 yet.
- **Does 500K fit next to a 16 GB model in 24 GB? Not fully on GPU at good speed.**
  - 500K at f16 is 15.3 GiB of KV, plus about 14.2 GiB of weights on GPU for UD-IQ4_XS. That is too much.
  - 500K at q8_0 is 8.1 GiB, plus 14.2 GiB of weights, plus a dense compute buffer. That only fits at -ub ≤ 8 with
    a 3-bit model, and prefill becomes extremely slow.
  - Realistic options:
    - (a) about **256K at f16 with UD-IQ4_XS, all on GPU**, once #386 is in the build.
    - (b) about **420–450K at f16 with the experts of the 12 non-looped layers on CPU** (GUESS: slower).
    - (c) 500K at q8_0 or q4_0 on the dense path with a tiny ubatch (slow prefill).
  - **1M is not practical on 24 GB.** It needs q4_0 KV (9 GiB) plus UD-IQ3_XXS (10.6 GiB) plus a dense buffer at
    -ub 8–16. That is borderline, with very slow prefill and a retrieval-quality risk from 4-bit keys.
- **Quality of the GGUFs:**
  - Unsloth UD quants from IQ4_XS up keep the **20 NVFP4 expert layers bit-exact** (native GGML NVFP4).
  - UD-Q8_K_XL is effectively the lossless original.
  - UD-IQ4_XS ≈ Q4_K_M ≈ Q4_K_XL: KLD 0.0109 / 0.0108 / 0.0107, which is within the noise floor.
  - **UD-IQ4_XS is the best quality per GB.**

---

## 1. Architecture (verified from code)

Primary sources:
- config.json, hf_quant_config.json and safetensors headers of
  https://huggingface.co/thinkingmachines/Inkling-2-Mini (commit 1fb4134, modified 20 Nov 2026 22:02 UTC)
- transformers `modular_inkling2.py` (main) and PR #51050 "Add Inkling2 Mini" (open, 20 Nov), which adds
  `models/inkling2_loop`
- llama.cpp upstream `src/models/inkling2.cpp` and `inkling2-loop.cpp` (PR #32694, merged 20 Nov 22:01 UTC)
- Unsloth fork PRs #385, #386, #389 and #390
- vLLM PR #69028 (open, 20 Nov) and the vLLM blog post of 20 Nov 2026

### 1.1 Layout

- 24 physical layers in 4 attention-residual blocks of 6.
  - Prelude: layers 0–5.
  - Loop core: layers 6–17, run **3 passes** with shared weights.
  - Coda: layers 18–23.
  - That gives 48 layer visits per token.
- Every pass **restarts from the prelude output**. A plain looped model would feed one pass's output into the next;
  here, passes 2 and 3 see the previous pass only through "messages".
- Hidden size 2304. 24 query heads, 8 KV heads, head_dim 128 (SWA layers have the same shape). Vocab 201,024 padded
  (200,058 real).
- Global (full-attention) layers are **5, 11, 17 and 23**: the last layer of each block. This is confirmed by
  `local_layer_ids` and by the global-only tensors (`q/k/v_input_norm`, `k/v_sconv.static_w/weight_proj`) in
  `hf_quant_config.json`. The other 20 layers use a sliding window of 1024.
- MoE in every layer:
  - 128 experts, top-8, no shared expert.
  - Sigmoid router with a selection bias, routing in fp32, route_scale 8.
  - "Softcapped SwiGLU" (GGUF calls it SiTU): gate softcap 4, up softcap 25.
  - Final logit softcap 30.
- Parameters: 26.4B total, 3.4B active, 5.4B "effective active" with 3 passes (model card).

### 1.2 Positions (there is no RoPE)

- The text model has **no RoPE**. llama.cpp sets rope type NONE and `rope_pattern` all false. The GGUF has
  `rope.dimension_count = 0`.
- **Relative bias, conditioned on content, in every layer:**
  - `r = clip(W_r x)` gives d_rel=16 numbers per head (`wr_du` [384, 2304]). It is L2-clipped to ≤ 8.0 after a
    per-channel scale.
  - `bias(d) = r · P[:, d]` with P [16 × 1024] per layer (`rel_logits_proj.proj`), for distances 0 ≤ d < 1024.
  - **The bias is zero for d ≥ 1024.** The reference code says: "The bias is zero outside 0 <= distance < rel_extent"
    (`InklingRelativeLogits`, transformers).
  - So the **global layers are NoPE beyond 1024 tokens**. Order information there comes only from the causal short
    convolutions and from causality.
- **Log scaling, global layers only:** `tau = 1 + 0.1 · ln(max(1, (pos+1)/8192))` multiplies q and r. It is identity
  below 8K. tau = 1.139 at 32K, 1.347 at 256K, 1.416 at 512K and 1.485 at 1M (computed). It sharpens attention as the
  context grows; it is built in, so there is nothing to set.
- **No YaRN or rope scaling is needed or applicable.** The GGUF `context_length` is 1,048,576 and tokenizer
  `model_max_length` is 1,048,576.
- The DSpark drafter alone uses RoPE (θ = 1e6, max_position 1,048,576).

### 1.3 Other attention details

- q passes through an L2 clip with a per-channel scale (`q_l2_clip.scale` [24, 128]). k is L2-clipped to
  ≤ 22.627 (= 16√2). Logits are scaled by 1/√128.
- **V is RMS-normalized without gain** (`use_value_norm_no_gamma`).
- Consequence: K and V have bounded, well-conditioned ranges. vLLM therefore offers **FP8 E4M3 KV with unit
  scales**: "FP8 uses E4M3 with unit scales for the model's clipped keys and normalized values" (vLLM PR #69028
  docs/models/inkling2.md).
- **Attention sink: one input-dependent logit per query and per head** (`attn_sink_proj` [24, 2304]), with a zero
  value. FA kernels only support per-head sinks, so llama.cpp folds the sink into the mask.
- Output gate: `sigmoid(W_g x)` multiplies the attention output elementwise (`gate_attn` [3072, 2304]).
- Global layers take **separate Q, K and V inputs**: three attention-residual queries and three input norms. They also
  use **dynamic K/V convolutions** (static taps plus per-head taps projected from the input).

### 1.4 "sconv": causal short convolutions

- `sconv` is a causal depthwise conv1d with kernel 4, a residual connection, and a 1/√(k+1) scale. The dynamic
  version scales by 1/√(2k+1).
- It sits in 4 places in every layer:
  1. on K, after projection and before the clip
  2. on V
  3. on the attention output, after o_proj (`attn_sconv`)
  4. on the MoE output (`mlp_sconv`)
- **Yes, it carries state like the conv of Mamba:** the last 3 inputs of every channel. There is no SSM.
  - llama.cpp keeps it as recurrent memory, which makes the model "hybrid" (`llama-memory-hybrid-iswa`).
  - Per slot: 3 × (2·1024 + 2·2304) = 19,968 f32 values = 78 KiB. Over 48 slots that is 3.66 MiB per sequence.
- Consequences in llama.cpp:
  - **No context shift and no KV-shift `--cache-reuse`.**
  - **Reusing the prompt cache after a divergence needs context checkpoints.** The SWA ring needs them anyway.

### 1.5 "attn_res": block attention residuals

- This is Kimi's "Attention Residuals", arXiv 2603.15031; the vLLM blog links it.
- The plain residual sum is replaced by softmax attention over depth:
  - The keys and values are RMS-normalized (no gain) states: the completed outputs of earlier 6-layer blocks plus the
    current partial block.
  - Each sublayer has its own learned fp32 pseudo-query (`attn_res.attn_queries.N`, `mlp_queries.N`).
  - Global layers have 3 queries (Q/K/V). The output head has its own query (`output_query`).
- `n_layers_per_attn_res_block = 6`: one pass of the core produces exactly 2 blocks.

### 1.6 Messages between passes ("controllers")

- In passes 2 and 3, each core sublayer input (q, k, v and MoE) reads a message from the previous pass's 2 blocks.
  The read is an attention-residual read with learned queries (`middle_cycle_cross_pass_queries` and
  `..._kv_queries`, [24, 2304] each).
- A rank-64 controller merges it per channel:
  ```
  h   = D [rms(in); rms(msg)]
  out = (1 − tanh(F h)) · in + tanh(G h) · msg
  ```
- In later passes the q, k and v inputs of the SWA layers differ too, so **K/V really differ per pass**. That is why
  every pass needs its own cache.

### 1.7 KV per pass: confirmed everywhere

- transformers PR #51050 docs: "Every pass through the loop layers keeps its own keys, values and convolution
  states, so the cache has one layer per layer visit (48 for the released checkpoint)."
- llama.cpp upstream `inkling2-loop.cpp`: "share the physical weights, each cache slot keeps its own KV and conv
  state"; n_slot = 24 + 2·12 = 48.
- Unsloth #389: "each visit keeps its own KV cache, while the weights stay shared per physical layer". Unsloth GGUFs
  have `block_count 48` and a 48-entry SWA pattern with False at visits 5/11/17/23/29/35/41/47 (checked in the
  UD-IQ4_XS header).
- vLLM blog: "The model has 24 layers but 48 KV caches and 48 conv-state caches."
- **Sharing KV between passes is only an option for the variable-loop research checkpoint**
  (`TML-d24-varloop-research`):
  - vLLM: `loop_share_cache`. SGLang: `--inkling2-loop-share-cache`.
  - **Both reject it on the fixed Inkling-2-Mini.** llama.cpp has no sharing.
  - With sharing, "each pass overwrites the keys and values of its tokens, so later tokens read the last pass's".
  - On vLLM GB200 it only raised capacity from 175K to 194K tokens, because the conv caches stay per pass (vLLM blog).

### 1.8 Native precision (hf_quant_config.json, `quant_method: inkling2`)

- Routed experts:
  - layers 0–19: **NVFP4** (e2m1, block 16, E4M3 scales, "fouroversix_mae" scale rule, per-token activation quant)
  - layers 20–23: **MXFP8** (e4m3, block 32, ue8m0 scales)
- Everything else is BF16: attention, router, embedding, unembed and vision. attn_res queries and gate biases are fp32.
- The checkpoint is 19.53 GB (index `total_size` 19,525,870,752) plus `mtp.safetensors` (0.64 GB, BF16).
- The TM blog says the experts were **trained in NVFP4 from pretraining through RL**, and the last four layers in
  MXFP8, so the release has "no conversion loss".
- **There is no real BF16 checkpoint.** The "BF16" GGUFs (ggml-org, AtomicChat) and MLX-bf16 are dequantized
  expansions (52.2 GB) with no quality gain.
  - `tbmod/Inkling-mini-bf16` is a broken test fixture (web search).
  - Transformers dequantizes on load, and with `dtype=auto` it loads in fp32 unless top-level `dtype` is set
    (HF discussion #1, 20 Nov).

### 1.9 DSpark drafter (`mtp.safetensors` → GGUF `general.architecture = dflash`)

- 3 layers. SWA pattern [SWA, **global**, SWA], window 1024, RoPE θ = 1e6. Dense MLP 9216.
- It has K/V projections that take the target's hidden states as context (`k_proj_ctx` / `v_proj_ctx`).
- It reads target visits [5, 23, 41, 48]: the prelude, pass 2, pass 3 and the final norm. Block size 8, Markov head
  rank 256.
- Its single global layer keeps **its own KV for the whole context**:
  - 4 KiB per token at f16, which is 2 GiB at 512K and 4 GiB at 1M
  - use `-ctkd/-ctvd q8_0` to halve it
- It borrows the target's embedding and LM head.
- Unsloth drafter files: `dspark-Inkling-2-Mini-Q8_0.gguf` 0.40 GB and BF16 0.65 GB.
  - Use `--spec-type draft-dspark --spec-draft-n-max 3` (clamped to 7).
  - Do not pin it with `-devd`.
  - Source: Unsloth `dspark/README.md`.

---

## 2. KV memory and llama.cpp flags

### 2.1 Per-token and fixed costs (computed from the code above)

Global KV per token: 8 × 8 × 128 × 2 = 16,384 elements.

| KV type | B/token | 256K | 384K | 480K (491,520) | 512K (524,288) | 768K | 1M (1,048,576) |
|---|---|---|---|---|---|---|---|
| f16/bf16 | 32,768 | 8.0 GiB | 12.0 | 15.0 | **16.0** | 24.0 | **32.0** |
| q8_0 | 17,408 | 4.25 | 6.38 | 7.97 | **8.5** | 12.75 | **17.0** |
| q5_1 | 12,288 | 3.0 | 4.5 | 5.62 | 6.0 | 9.0 | 12.0 |
| q5_0 | 11,264 | 2.75 | 4.12 | 5.16 | 5.5 | 8.25 | 11.0 |
| q4_0 | 9,216 | 2.25 | 3.38 | 4.22 | **4.5** | 6.75 | **9.0** |
| K q8_0 + V q4_0 | 13,312 | 3.25 | 4.9 | 6.1 | 6.5 | 9.75 | 13.0 |

Notes on the last row: mixing K and V types in FA on CUDA needs `GGML_CUDA_FA_ALL_QUANTS` (GUESS that it
applies here).

Fixed costs:
- **SWA ring:**
  - The ring holds `GGML_PAD(min(n_ctx, 1024 + n_ubatch), 256)` cells × 40 slots × 4 KiB (f16).
  - That is 1280 cells (200 MiB) at -ub ≤ 32, 1536 cells (240 MiB) at -ub 512, and 3072 cells (480 MiB) at
    -ub 2048. q8_0 roughly halves it.
  - Source: `llama-kv-cache-iswa.cpp`.
  - **Never use `--swa-full`.** It makes all 40 SWA slots full length: 160 KiB per token at f16, five times the global
    KV.
- **Conv / recurrent state:** 3.66 MiB per sequence.
- **DSpark:** 4 KiB per token f16 (2.1 KiB at q8_0) plus 0.40 GB of weights. Its verify blocks also go through the
  dense path (see 2.2).

GPU-resident weights (GGUF size minus `token_embd`, which stays on the CPU; computed):

| File | GiB on GPU |
|---|---|
| UD-Q8_K_XL | 20.4 |
| UD-Q4_K_XL | 16.0 |
| UD-Q4_K_M | ≈15.0 (assuming a Q8_0 embedding) |
| **UD-IQ4_XS** | **14.2** |
| UD-Q3_K_XL | 12.4 |
| UD-IQ3_XXS | 10.6 |
| ggml-org IQ4_NL | ≈16.0 |

The vision projector `mmproj-F16` adds 0.64 GB. Leave it out for long text work.

### 2.2 The compute-buffer trap: the dense relative-bias mask

- **Upstream** (`build_attn` for `hybrid_iswa_rel`) builds, for every attention call, a dense per-head mask:
  ```
  kq_mask = kq_b (gathered rel bias − sink) + mask
  ```
  - Its shape is [n_kv, n_tokens, 24 heads] f32, cast to f16 for FA.
  - The host also fills an I32 distance table of n_kv × n_tokens per ubatch
    (`llama_kv_cache::set_input_relative_pos`).
- **Measured** by HF user Quidow (unsloth GGUF discussion #2, 20 Nov 21:40 UTC; 2×3090, UD-Q8_K_XL, b12568-mix):
  - `-c 262144 -ctk q8_0 -ctv q8_0 -fa on`: compute buffer **~26 GiB per card at the default -ub 512** (~42 GiB with
    pipeline parallelism).
  - **~6.9 GiB at -ub 128.**
  - That is ≈ **208 B × n_ctx × n_ubatch**.
  - Projections (computed): 512K at -ub 32 → 3.25 GiB, -ub 16 → 1.6 GiB, -ub 8 → 0.8 GiB. 1M at -ub 16 → 3.25 GiB.
  - Also: past n_kv·n_ub·n_head > 2³² the binbcast aborts with `GGML_ASSERT(s2 <= UINT32_MAX)` (Unsloth #385).
- **Another report** (Windsage, same thread): a 32 GB RTX 5090 with Q4_K_XL, 132K and q8 cache only ran with most
  experts on CPU, which was "not usable".
- **Unsloth #385**, "chunk the relative-bias attention over query rows" (open, 20 Nov):
  - It chunks queries so each chunk's bias stays ≤ 2²⁹ elements.
  - But chunks are padded to 64 rows, so at 512K/1M one chunk is still 64 × n_kv × 24 × ~9 B = 6.5 / 13 GiB.
  - Conclusion: **it helps at moderate context, not at 512K+.** There a small ubatch (≤ 32) is still needed.
- **Unsloth #386**, "banded flash attention for the relative bias" (open, 20 Nov), adds the op
  `GGML_OP_FLASH_ATTN_EXT_BANDED`:
  - It has a CUDA split-KV decode kernel and a tensor-core prefill kernel, with per-query sinks.
  - Only the 1024-wide band gets the bias, and the sink becomes a per-query sink. No dense mask is built.
  - **It engages only when all of these hold:**
    - FA is on
    - the cache is position-contiguous with a single stream and a single sequence in the ubatch (so **-np 1**)
    - **the K/V types are F32, F16 or BF16** (no quantized or scaled K/V)
    - head size is 64 or 128
    - **the ubatch has more than 32 tokens**
  - Smaller ubatches (decode, spec-verify blocks) stay dense so the graph can be reused.
  - At reserve time it sizes the buffer for the banded path: "the dense fallback is unallocatable at large n_ctx".
  - Banded compute ≈ 2 f16 masks of n_ctx × n_ub. That is 1 GiB at 512K/-ub 512 and 2 GiB at 1M/-ub 512
    (computed). So keep -ub ≤ 512 at 1M.
  - Quidow asked whether the banded path will get q8_0 support; there was no answer at the time of writing.
- **Pin status:**
  - Unsloth pinned #385 and #386 in `scripts/unsloth/pr-set.json` at 20:41 UTC.
  - **The b12568-mix-8eebad4 (21:12 UTC) and b12572-mix-8eebad4 (21:54 UTC) release notes do not list them.** They
    list #389 (loops), #390 and ggml-org #32218 (DSpark).
  - GUESS: the pins conflicted with #389, since #386 is based on the pre-loop graph.
  - **Check the release notes, and `test-backend-ops -o FLASH_ATTN_EXT_BANDED`, before relying on the banded path.**
- **Decode risk (GUESS):**
  - Decode of a single token on the dense path at 1M costs about 0.2 GiB.
  - DSpark verify blocks of 4–8 tokens cost 0.8–1.7 GiB at 1M.
  - If the reserve was sized for banded prefill only, the scheduler may need to grow the buffer during decode, which
    could run out of memory at very long contexts. Test with the drafter on.

### 2.3 Flag-by-flag

- **`-fa on`:** required for the banded path. Quantized V needs FA anyway.
- **Quantized KV (`-ctk/-ctv q8_0`, `q5_1`, `q4_0`):**
  - All of them work on the dense path. Hadamard rotation turns on automatically for quantized K/V with head_dim a
    multiple of 64 (`llama-kv-cache.cpp`, `LLAMA_ATTN_ROT_DISABLE` turns it off).
  - **They disable banded FA**, so long-context prefill needs a tiny ubatch.
  - Quality risk (GUESS): keys are clipped and values normalized, so q8_0 should be close to lossless (vLLM ships
    unit-scale FP8 as an option). q4_0 *keys* are risky for NoPE long-range retrieval in the global layers. Nobody has
    published KV-quant evals; test with NIAH or MRCR.
- **`--swa-full`:** never (see 2.1).
- **`--ctx-checkpoints N` (default 32) and `--cache-ram` (default 8192 MiB):**
  - The model has SWA plus recurrent conv state, so the server can only reuse the cache after the prompt diverges by
    restoring a checkpoint.
  - Each checkpoint holds the SWA ring plus the conv state: **~240 MiB at f16 with -ub 512, ~480 MiB with -ub 2048**.
    32 checkpoints can therefore use 7.5–15 GiB of host RAM per slot. **Use `--ctx-checkpoints 8`–16.**
  - A saved prompt state at 500K f16 is about 15.5 GiB, which is larger than the default `--cache-ram` 8192. It is
    only useful when switching between conversations; size it to the container's RAM or set it to 0.
- **`-np`:**
  - The server may default to auto slots with `--kv-unified`. **Use `-np 1`.**
  - Several streams or interleaved sequences break the position-contiguity the banded path needs, and every slot
    shares the context.
- **`--kv-unified`:** has no effect at -np 1.
- **`-c`:**
  - Set it explicitly. The default 0 means "use the trained context" (1,048,576 here), and `--fit` (on by default)
    then offloads experts to the CPU or shrinks the context on its own.
  - Use `-ngl all` (or 99) plus an explicit `-ot` if you want to control expert placement.
  - n_ctx is padded to 256.
- **`-ub` / `-b`:**
  - Dense path: memory ≈ 208 B × n_ctx × n_ub, so at 512K+ use -ub 8–32.
  - Banded path: -ub 512 (1M) to 1024–2048 (≤ 256K).
- **Context shift / `--cache-reuse` with KV shifting:** not supported (recurrent state).
- **`--reasoning-budget`:** the parser sets `thinking_end_tags = {<|end_message|>}`, so a budget can force-close
  thinking (`common/parsers/inkling.cpp`). GUESS: not tested.

### 2.4 Which GGUF works with which build (affects correctness)

- **Unsloth GGUFs:**
  - `general.architecture = inkling2`, `block_count 48`, keys `inkling2.num_loops/loop.core_start/core_end`, tensors
    `loop_*`.
  - **They load only with Unsloth's #389.** Stock upstream fails with "tensor 'blk.24.attn_q.weight' not found"
    (unsloth discussion #6).
- **ggml-org GGUFs:** `inkling2_loop`, `block_count 24`, `loop.start/end/count`. They need upstream #32694 (merged
  20 Nov 22:01 UTC).
- **NVFP4 scale bug:**
  - Unsloth `Shard_Rewrite/` holds the same tensors in the #32694 layout and is "not for general use yet".
  - Unsloth `Shard_Rewrite/README.md`: "Stock #32694 needs one fix first: re-share the loop pass slots after the
    per-expert scale pass. Without it the later loop passes lose their per-expert scales and the output is wrong."
  - IndrasMirror README describes the same bug: "passes 2 and 3 of the loop ran their experts without the per-expert
    NVFP4 scale".
  - #389 already re-shares the slots after the scale pass (checked in its diff).
  - The ggml-org GGUFs have no NVFP4 tensors, so they are not affected.
- Layer split counts the 48 visits, which matters for multi-GPU only (Quidow).

---

## 3. Long-context quality evidence

Sources:
- Model card (https://huggingface.co/thinkingmachines/Inkling-2-Mini, release 20 Nov 2026): "supports a context
  window of up to 1M tokens".

| Benchmark | Inkling 2 Mini | Gemma 4 31B | Muse Glimmer | Qwen3.8-27B | Nemotron 3.5 Super VL |
|---|---|---|---|---|---|
| LongBench v2 | **66.9** | 52.9 | 33.1 | 52.3 | 62.1 |
| GraphWalks BFS 256K | **69.7** | – | – | 50.4 | 63.3 |
| MRCR v2 8-needle 256K–512K | **46.4** | – | – | 38.0 | 5.7 |

- **TM publishes no 1M results.**
- vLLM PR #69028 (20 Nov): "Needle-in-a-haystack, 4K–1M × 11 depths × 10 (TP4): 550/550". This was on native
  weights and is plain NIAH only.
- TM blog (https://thinkingmachines.ai/news/inkling-2-mini/):
  - "required 140% more inference compute to match the looped version's loss on 512k-token agentic traces" (so 512K
    traces are in-distribution).
  - "performances on long-context benchmarks improve with more passes … Gains are largest on long-context retrieval
    (MRCR)".
- Varloop research card (https://huggingface.co/thinkingmachines/TML-d24-varloop-research, 20 Nov), by number of
  passes:

| Passes | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| MRCR v2 8-needle 256K–512K | 27.2 | 65.2 | 89.2 | 93.4 | 92.1 |
| GraphWalks 256K | 23.5 | 56.0 | 64.3 | 64.3 | 63.8 |

  - **Never cut passes for long-context work.**
  - The research model at 3 passes scores 89.2 on MRCR against Mini's 46.4, but TM cautions against direct
    comparison and calls the model not for production.
  - GUESS: Mini's post-training cost MRCR.
- Model card limitations: "degraded performance in long multi-turn conversations"; repetitive reasoning loops ("We
  recommend setting limits on output tokens and agent turns").
- **No YaRN or rope scaling** (see 1.2). Position handling at 1M relies on NoPE plus log scaling, as trained.
- No independent long-context tests exist yet (release day).
- GUESS on decode at long context:
  - Every decoded token reads all 8 global KV slots. At 500K that is 15.3 GiB at f16 or 8.1 GiB at q8_0.
  - At ~896 GB/s, f16 decode at 500K is bandwidth-bound at roughly ≤ 50 tok/s from KV alone; q8_0 at ≤ 90.
  - DSpark verify blocks amortize these reads, so the drafter is worth more at long context.

---

## 4. Quantization quality

### 4.1 What is actually inside the Unsloth UD GGUFs

Parsed from the GGUF headers only (range request on the tensor-info header, no weights downloaded); repo
https://huggingface.co/unsloth/Inkling-2-Mini-GGUF, sha 7debc57 of 20 Nov 22:18 UTC.

| File (GB) | Experts L0–19 | Experts L20–23 (orig. MXFP8) | Attention | output / token_embd |
|---|---|---|---|---|
| UD-Q8_K_XL (22.87) | **NVFP4 (bit-exact)** | **BF16 (lossless)** | BF16 | BF16 / BF16 |
| UD-Q4_K_XL (17.63) | NVFP4 | Q8_0 | Q8_0 | Q8_0 / Q8_0 |
| **UD-IQ4_XS (15.73)** | **NVFP4** | gate_up Q5_K×2, Q4_K, IQ4_XS; down Q5_0×3, IQ4_NL | mostly Q8_0, some Q6_K/Q5_K | Q6_K / Q8_0 |
| UD-Q3_K_XL (13.63) | down NVFP4; gate_up NVFP4 in 12 layers, IQ2/IQ3 in 8 | down IQ4_NL | Q8_0/Q6_K/Q5_K/Q4_K | Q5_K / Q5_K |
| UD-IQ3_XXS (11.66) | down NVFP4; gate_up IQ2_XXS/XS/S + IQ3_XXS | down IQ4_NL | mixed Q8–Q4_K | Q5_K / Q4_K |

- UD-Q8_K_XL therefore **is the original model in GGUF form**. "KLD vs UD-Q8_K_XL" means KLD against the true model.
- Unsloth KLD (GGUF README) and the same-top-token rate:

| Quant | KLD | Same top token |
|---|---|---|
| IQ3_XXS | 0.0269 | 94.7% |
| Q3_K_XL | 0.0174 | 96.3% |
| IQ4_XS | 0.0109 | 97.7% |
| Q4_K_M | 0.0108 | 97.9% |
| Q4_K_XL | 0.0107 | 98.0% |

- 1–2-bit quants run 0.06–0.09.
- Noise floor: Unsloth #386 measured **KLD 0.006 between `-b 2048` and `-b 512` of the same build** on Inkling-2-Small.
  So differences below ~0.005 are noise. IQ4_XS, Q4_K_M and Q4_K_XL are equivalent, and **IQ4_XS saves 1.9 GB**
  (about 60K tokens of f16 KV).
- **k-quant quirk:** the expert down rows are 1152 wide, which is not a multiple of 256. So k-quants and IQ4_XS
  cannot store `ffn_down_exps`, and llama.cpp substitutes 32-block types (Q8_0, Q5_x, IQ4_NL). Preset names are
  misleading here (AtomicChat GGUF README).

### 4.2 Other comparisons

- **ggml-org/Inkling-2-Mini-GGUF:**
  - KLD vs BF16 on wikitext-2 (40 × 512): **Q8_0 0.0030 (97.6% top-1), IQ4_NL 0.0095 (95.5%)**.
  - Their IQ4_NL **re-quantizes the NVFP4 experts to IQ4_NL**, which loses precision a second time, at 17.6 GB.
  - Prefer Unsloth UD-IQ4_XS for quality per GB (GUESS, because the corpora differ).
- **AtomicChat/Inkling-2-Mini-GGUF:** plain presets (Q4_K_M 17.4 … Q8_0 27.7) and early 1-bit files. No KLD yet. Built
  for PR #32695.
- **vLLM / SGLang** serve the native NVFP4 + MXFP8 directly (no conversion).
  - SGLang GSM8K: GB300 fixed-loop 94.01%, H200 93.93%, varloop 87.4%.
  - The SGLang cookbook says the RTX 5090 (32 GB) caps context at 65,536, or 32,768 with DSpark.
- **MLX:** nativ-community/Inkling-2-Mini-nvfp4 keeps native precision, with "all 1,271 target tensors exactly equal".
- **Abliterated / uncensored builds (none usable yet as of 20 Nov 22:30 UTC):**
  - `AtomicChat/Inkling-2-Mini-Uncensored-GGUF`: "Status: in progress". Only mmproj so far; a LoRA and GGUFs are
    planned, built by removing the refusal direction.
  - `IndrasMirror/Inkling-2-Mini-XQ-Uncensored`: "Draft, not released". It targets their own Xolotl engine.

---

## 5. Sampling, reasoning effort, tool calling and template quirks

- **Sampling:**
  - TM `generation_config.json`: `do_sample: true, temperature: 1.0`.
  - Unsloth guide and GGUF metadata (`general.sampling.*`): **temp 1.0, top_p 1.0, top_k 0, min_p 0.0**, so llama.cpp
    picks them up as defaults.
  - Neither vLLM nor SGLang recommends anything else.
  - For looping reasoning, TM recommends output-token and turn limits, not penalties.
- **Reasoning effort** (chat_template.jinja):
  - `reasoning_effort` accepts a string or a float in [0, 0.99]. The strings map to:
    - none 0.0
    - minimal 0.1
    - low 0.2
    - medium 0.7
    - **high 0.9 (default)**
    - xhigh 0.99
    - max 0.99
  - The template emits `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>` **just before the
    first non-system message**.
    - **Changing the effort mid-conversation therefore changes an early part of the prompt and invalidates the prompt
      cache**, which means a full re-prefill at long context. Keep it fixed per conversation.
  - In llama-server, pass it as the `reasoning_effort` request field, or as `chat_template_kwargs: {"reasoning_effort":
    0.35}` for numbers.
  - "Setting reasoning effort to its minimum does not fully disable reasoning" (card). The nativ-community MLX card
    says the same of `none`.
  - TM ran its DGX Spark efficiency demo at low effort.
- **Output format:**
  - `<|message_model|><|content_thinking|>…<|end_message|><|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>`.
  - **There can be several thinking and text blocks per turn.**
  - EOS is `<|content_model_end_sampling|>` (200006).
  - The template has no generation-prompt branch; the model emits `<|message_model|>` itself.
- **Tool calls:**
  - Format: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`.
  - Tool declarations come **first in the prompt, before the system prompt**: `<|message_system|>tool_declare<|content_xml|>` with
    JSON, `sort_keys`. Changing the tool list invalidates the whole cache. llama.cpp needed `jinja sort_keys`
    (#32366, merged 16 Nov).
  - The template raises an exception on **arguments given as a JSON string** ("must be a parsed object"). Clients and
    frontends must pass dicts.
  - Tool results use the header `<|message_tool|>NAME`, so they need `name` or a matching `tool_call_id`.
  - Images go only in user and tool messages. There is no audio.
  - Parsers:
    - llama.cpp: `common/parsers/inkling.cpp` (#32381, merged 16 Nov), lazy grammar triggered on
      `<|message_model|>` followed by a name.
    - vLLM and SGLang: `--reasoning-parser inkling`; tool parser `inkling` (vLLM) or `inkling2` (SGLang).
- **reasoning_content is re-rendered in history when present.** Send it back in agent loops (or use
  `--reasoning-preserve`) so the rendered prompt matches the cached tokens. Otherwise each turn needs a checkpoint
  restore.
- **Agentic caveat (card):**
  - Less reliable at detailed instructions.
  - "may take destructive actions … without confirmation".
  - Weaker outside English; Chinese testing showed mixed languages.

---

## 6. Suggested starting configs for 24 GB (GUESS: budgets computed, not measured)

Assume about 23.3 GiB usable after the CUDA context, on a GPU not shared with other running engines. **Check
`nvidia-smi`: the GPU is shared with other containers.** Text only, no mmproj.

1. **Best quality and speed, about 256K** (needs a build with #385 and #386):
   - Settings: `UD-IQ4_XS`, `-c 262144 -fa on -ctk f16 -ctv f16 -np 1 -ub 512 -b 2048 -ngl all --ctx-checkpoints 12`.
   - Budget: 14.2 + 8.0 + 0.24 + ~0.6 compute + misc ≈ 23.2 GiB. That is tight.
   - Use UD-Q3_K_XL (12.4) for headroom or for the drafter (+0.4 GB plus 1 GiB of draft KV at 256K).
2. **About 420–450K at f16** (best quality at that length, slower):
   - Settings: UD-IQ4_XS, with the experts of the 12 non-looped layers (0–5, 18–23, ≈ 7.2 GB) on CPU:
     `-ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_(gate_up|down)_exps\.=CPU"`.
   - GPU budget: ≈ 7.5 + 13.3 (425K f16) + 0.24 + ~0.8 ≈ 21.9 GiB.
   - The looped core (36 of 48 visits) stays on GPU.
   - Decode adds about 0.44 GB of CPU expert reads per token. Prefill streams about 7 GB per ubatch over PCIe.
     (GUESS; the speed researcher should measure.)
3. **500K "because we can"** (works with today's prebuild; dense path):
   - Settings: `UD-Q3_K_XL -c 524288 -ctk q8_0 -ctv q8_0 -fa on -np 1 -ub 16 -b 16`.
   - Budget: 12.4 + 8.5 + 0.11 + 1.6 ≈ 22.6 GiB.
   - Prefill of 500K at -ub 16 will be very slow (tens of minutes, GUESS).
   - With q4_0 V (`-ctv q4_0`), KV drops to 6.5 GiB and leaves room for UD-IQ4_XS.
4. **1M:**
   - Only with `-ctk q4_0 -ctv q4_0` (9 GiB) plus UD-IQ3_XXS (10.6) plus -ub 8 (1.6 GiB dense) ≈ 21.5 GiB.
   - Possible on paper, impractical in use (hour-scale prefill GUESS, 4-bit key retrieval risk).
   - vLLM is out of range here: native weights are 19.5 GB, and its BF16/FP8 KV is 32/16 KiB per token.

---

## 7. Source list (all accessed 20 Nov 2026)

- Model card, configs and headers: https://huggingface.co/thinkingmachines/Inkling-2-Mini (README release date
  "November 20, 2026"; config.json, hf_quant_config.json, chat_template.jinja, generation_config.json,
  tokenizer_config.json, model.safetensors.index.json, safetensors headers)
- Varloop: https://huggingface.co/thinkingmachines/TML-d24-varloop-research
- TM blog: https://thinkingmachines.ai/news/inkling-2-mini/
- HF blog: https://huggingface.co/blog/inkling2mini
- transformers:
  - `src/transformers/models/inkling2/modular_inkling2.py` (main, added in #50682 on 12 Nov)
  - PR #51050 "Add Inkling2 Mini" (open, 20 Nov): `models/inkling2_loop`, docs `inkling2_loop.md`
  - Inkling 1 `modular_inkling.py`: `InklingRelativeLogits`
- llama.cpp upstream:
  - `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp` (`build_inp_mem_hybrid_iswa_rel`,
    `build_attn`), `src/llama-kv-cache.cpp` (`set_input_relative_pos`, attn rotation), `src/llama-kv-cache-iswa.cpp`
    (SWA size), `common/arg.cpp` / `common.h` (defaults), `common/parsers/inkling.cpp`
  - PRs: #32694 (merged 20 Nov 22:01 UTC), #32695 (open), #32217, #32429, #32657, #32669 (open), #32218 DSpark
    (open), #32381, #32366
- Unsloth fork https://github.com/unslothai/llama.cpp:
  - PRs #385 (chunk), #386 (banded FA), #389 (loops), #390 (DSpark fixes)
  - `scripts/unsloth/pr-set.json`, `scripts/unsloth/feature-checks.json`
  - releases b12568-mix-8eebad4 (21:12 UTC) and b12572-mix-8eebad4 (21:54 UTC)
- Unsloth GGUF https://huggingface.co/unsloth/Inkling-2-Mini-GGUF: README (KLD table), `dspark/README.md`,
  `Shard_Rewrite/README.md`, discussions #2 and #6 (20 Nov)
- Unsloth guide: https://unsloth.ai/docs/models/inkling-2-mini
- ggml-org GGUFs: https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF and
  https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF (`--override-kv inkling2_loop.loop.count=int:N`)
- vLLM:
  - PR #69028 (docs/models/inkling2.md: SM120/SM121 KV dtypes, GB10 commands)
  - PR #69021 (SM12x shared-memory fix)
  - recipe https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini
  - blog `vllm-project.github.io/_posts/2026-11-20-inkling2-mini.md`
- SGLang: PR #51926; cookbook https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini
- Third party:
  - AtomicChat/Inkling-2-Mini-GGUF (k-quant down_exps note)
  - AtomicChat/Inkling-2-Mini-Uncensored-GGUF
  - IndrasMirror/Inkling-2-Mini-XQ-Uncensored
  - nativ-community/Inkling-2-Mini-nvfp4
