# Inkling 2 Mini at 0.5–1M tokens on the RTX 5090 Laptop: attention, KV, prefix reuse, evals

Night research 2, written 21–22 Nov 2026. Primary sources are linked inline (arXiv, engine code and docs,
NVIDIA docs); section 7 lists them. **GUESS** marks my own inference or estimate. Code facts about NInfer-all
come from reading `/opt/src/ninfer-all` on our container (our patch branch, 395ce8b + c221cf23 + e93fca1d),
read-only, on 21 Nov ~23:30 UTC.

Setting: 24 q / 8 KV heads × 128; 8 global KV caches (visits 5, 11, 17, 23, 29, 35, 41, 47); NoPE beyond 1,024
(the relative bias is zero for d ≥ 1024); per-query, per-head sink logit with zero value; elementwise
`sigmoid(W_g x)` output gate computed from the layer input; q/k L2-clipped, V RMS-normed. Global KV: q8 17 KiB/token
(136-B slots: 128 int8 + 4 F16 scales), q4+WHT 9 KiB/token (72-B slots).

---

## 0. TL;DR: what to build or test, in order

| # | What | Exact? | Expected gain (GUESS unless noted) | Effort |
|---|---|---|---|---|
| 1 | **Decode attention: stop running single-token decode on 1 of 8 warps.** Uniform decode uses `attention_kernel<8>` (8 warps, warp r = row r), so a 1-row decode computes on one warp per CTA, which loops over the 3 heads. Launch `attention_kernel<1>` (warp per head, 128 threads; it already exists for non-uniform rows) when `t == 1`; then a tensor-core rewrite (keys on the M side, INT8 mma for q8 keys, cp.async ring). | yes | Today's kernel runs at **1.4–2.0 G (key, KV-head) pairs/s whether the KV is q4 or q8**, i.e. it's latency-bound, not bandwidth-bound. Bandwidth-bound at 700 GB/s would be 2.6 G/s (q8) or 4.9 G/s (q4). **968K decode: q8 19 → ~30 tok/s, q4 24 → ~45; 387K q4 47 → ~70.** | step 1: an hour; rewrite: 2–3 days |
| 2 | **Prefill far kernel to FA2 class, then INT8 QK^T.** 32 rows per warp, cp.async K/V prefetch overlapped with the other GEMM, ldmatrix B fragments, raw q8 tiles in smem. Then QK^T on `mma.m16n8k32.s8` straight from q8_0 keys (k = 32 = one q8_0 block). Keep PV in F16 with FP32 accumulation and the 2^15 P scale. **No FP8 P at 1M.** | ≈ (INT8 Q error, validate) | Far attention now ≈ 60 TFLOPS effective, against a ~90–110 TFLOPS F16/FP32-acc peak at 2.2–2.6 GHz. **1.6–2× attention → 968K read 20.7 → ~13–15 min; 387K 1,445 → ~2,000 tok/s.** | 3–5 days |
| 3 | **Make 1M-document reuse work.** NInfer keeps Inkling images only at turn ends, at the end of leading system messages or tools, and at declared cache boundaries; the host store defaults to 8 GiB (smaller than one 512K q8 image), and Inkling has no disk tier. Fixes: put the document in a leading system message, or mark a cache boundary; raise `--host-cache-mib` to ~19 GiB; port the disk tier or slots to Inkling. | yes | **A new question on a cached 968K document: 21 min → ~1 s** (17 GiB host-to-device at ~25–55 GB/s) or ~2.7 min from the current 110 MB/s disk | config: minutes; disk tier: 1–2 days |
| 4 | **Quest-style top-k pages on the 8 global visits.** Opt-in, and also usable as a lossless self-speculative draft (TriForce/MagicDec style). Page = 64 keys, per-channel min/max metadata (~4 B/token per visit-head, 256 MiB at 1M), budget 8–32K keys per KV head (union over its 3 q heads). | no (or yes as a draft) | Decode reads drop 15–40× → **1M decode ~60–90 tok/s** if expert misses stay small. As a draft verified by #1: ~1.5–2× over exact AR at ≥500K. | 1 week |
| 5 | **Gate everything above on evals.** Use NeMo-Skills against our endpoint (`--server_type=openai`): mrcr, graphwalks, longbench-v2, ruler2. Add NoLiMa-Hard (latent retrieval, short) and BABILong 1M. TM's targets: **MRCR v2 8-needle 256–512K 46.4, GraphWalks BFS 256K 69.7, LongBench v2 66.9.** | — | Catches what NLL and needles miss (the F16 underflow showed only at 694K) | a day to wire up; nights to run |

KV compression (section 4): the next steps are **K8V4 (13 KiB/token)** and **F16 for the last 1,024 global tokens** (32 MiB). Below 4 bits there is little long-context (≥128K) evidence; our own 196K NLL test is better evidence than the literature. Batching the 8 visits is impossible because they are sequential; batching *tokens* (spec verify) is the real lever (2.3).

**Measure before building.**
- **Profile decode at 968K with nsys.** Split attention from expert-miss time; at 1M the elastic expert cache is small.
- **Profile `attention_kernel<8>` with ncu.** Check achieved occupancy, issue-slot use and DRAM throughput.
- **Log the SM clock during a long prefill.** Use `nvidia-smi --query-gpu=clocks.sm,power.draw -lms 500`; max is 3,090 MHz, the power limit 175 W. The peak FLOPS estimates depend on it.

---

## 1. Where the time goes now (derived from our measurements)

### 1.1 Decode

Base cost: decode at short context costs 8.2 ms with experts on the GPU (122 tok/s) and 8.8–8.9 ms with host
experts (112–114 tok/s). Attention cost is A = t − base. Pairs = tokens × 8 visits × 8 KV heads.

| Run | KV | t (ms) | A (ms) | Pairs | Pair rate | Effective BW |
|---|---|---:|---:|---:|---:|---:|
| 124K, 128 splits | q8 | 12.9 | ~4.7 | 7.96 M | 1.7 G/s | ~460 GB/s |
| 387K, IQ4_XS, host experts | q4 | 21.3 | 12.5 | 24.8 M | 2.0 G/s | ~285 GB/s |
| 387K, Q4_K_XL, host experts | q8 | 23.3 | 14.4 | 24.8 M | 1.7 G/s | ~470 GB/s |
| 968K, IQ4_XS, host experts | q4 | 41.0 | 32.2 | 61.9 M | 1.9 G/s | ~275 GB/s |
| 968K, Q4_K_XL, host experts (serving) | q8 | 51.8 | ≤42.9 | 61.9 M | ≥1.44 G/s | ≤390 GB/s |

- **The pair rate is flat across q4 and q8,** so decode attention is bound by instructions and latency, not by bytes.
  - That matches PyTorch's INT4 GQA finding: unoptimized INT4 decode ran as slow as BF16 ([blog](https://pytorch.org/blog/int4-decoding/)).
  - It explains why `NINFER_INKLING_DECODE_SPLITS=128` helped (more CTAs gave more latency hiding).
- **Why, from the code** (`kernels.cu` ~858–1060, launcher ~2075):
  - Uniform decode (one sequence, 1..8 rows) launches `attention_kernel<8>`: grid (1, 8 KV heads, splits), 256
    threads.
  - Warp r computes row r and loops over all 3 heads. With one decode row, **7 of the 8 warps only help load tiles.**
  - Each tile is 16 keys, loaded synchronously (global → dequant → smem) between two `__syncthreads`, with no prefetch.
  - The math is scalar FMA plus a 16-shuffle butterfly per key group, and `expf` with no folded log2e.
  - GUESS: at ~100 registers per thread (not checked; read it with `cuobjdump --dump-resource-usage` or ncu) and 256
    threads, about 2 CTAs fit per SM, so **~2 computing warps per SM.**
  - GUESS: that gives ~1.3–2 G pairs/s at 2.2 GHz, which is what we see.
- **Bandwidth ceilings** at 700 GB/s (78% of 896):
  - q8 (272 B/pair): 2.6 G pairs/s, a 1.5× ceiling over today
  - q4 (144 B/pair): 4.9 G pairs/s, a 2.5× ceiling
  - F16 (512 B/pair): 1.4 G pairs/s
- **The q4 KV only pays off for decode once the kernel is fixed.**

### 1.2 Prefill

- **Attention FLOPs per token at depth x:** 8 visits × 24 heads × 128 × 2 GEMMs × 2 = 98,304·x. Over an N-token
  prompt that is 98,304·N²/2.
- **387K, experts on the GPU:** 7.4 PFLOP of attention.
  - Total 268 s at 1,445 tok/s.
  - Non-attention is about 387K / 2,630 tok/s ≈ 147 s, leaving ~120 s of attention.
  - That is **~60 TFLOPS effective** in the far kernel.
- **968K, host experts:** 46 PFLOP.
  - 1,242 s total. Non-attention is ~330 s at 2,922 tok/s, plus GUESS ~150 s of expert streaming because the expert
    cache shrinks.
  - That leaves ~760 s of attention: again **~60 TFLOPS**, about 60% of the 968K read.
- **Peak F16 mma with FP32 accumulate on this chip** (section 3.2): 512 FLOP/clk/SM × 82 SMs = 42 TFLOPS per GHz,
  so ~92 TFLOPS at 2.2 GHz and ~109 at 2.6 GHz. GUESS: the sustained clock under a 175 W limit is unknown.
- **The far kernel sits at ~55–65% of peak.** FA2 reaches about the F32-accumulate spec peak on a desktop 5090
  (3.2).

---

## 2. Decode attention at 0.5–1M (question 1)

### 2.1 Exact decode kernels

- **FlashDecoding** ([Dao et al. blog, Oct 2023](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)): split-K over keys plus a log-sum-exp
  combine. NInfer already does this (`decode_splits_full`, combine kernel, ≤128 splits).
  - The gap is inside the split.
  - FA2's split-KV path uses kBlockM 64, kBlockN 128 for d=128, 4 warps, cp.async, and combine kBlockM 4
    ([flash_fwd_launch_template.h](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/flash_fwd_launch_template.h)).
- **FlashInfer's tensor-core GQA decode** (`use_tensor_cores=True`) folds the head group into the MMA's row dimension.
  The docs say it is faster for large group sizes; a third-party heuristic uses it from group ≥4
  ([FlashInfer docs](https://docs.flashinfer.ai/api/attention.html), [paper 2501.01005](https://arxiv.org/abs/2501.01005)).
  - With 3 heads, put the **keys on M** instead: S^T = K·Qᵀ, M = 16 keys, N = 8 columns (3 heads, or 3 heads × up to
    2 tokens; 3 n-tiles cover a verify block of 8 tokens), K = dims.
  - For PV: Oᵀ = Vᵀ·Pᵀ, with V loaded through `ldmatrix.trans`.
  - Utilization is 3/8 of the MMA, but the decode needs only ~3 MAC/byte, far below the tensor rate, so it stays
    bandwidth-bound (GUESS).
- **INT8 keys without dequantization (GUESS, design):**
  - `mma.sync.m16n8k32.s32.s8.s8` with A = 16 keys × 32 dims is exactly one q8_0 block per key row.
  - S = Σ_b d_k[key,b]·d_q[head,b]·dot_b: 4 MMAs plus 16 FMAs per thread per 16-key tile.
  - The query is quantized once per step per block, which adds error; validate with NLL. Alternatively keep F16 for
    the query and dequantize K in registers with the magic-number trick.
  - V: int8 → F16 in registers (2 ALU ops per 2 values), then F16 mma with FP32 accumulation.
- **PyTorch/FBGEMM INT4 GQA decode** ([blog](https://pytorch.org/blog/int4-decoding/)) lists the concrete
  fixes that took INT4 decode from "as slow as BF16" to 1.8× (A100) and 1.9× (H100):
  - unrolled K loads, V prefetch during the other GEMM, vector loads (with alignment-friendly row layouts)
  - softmax on MMA fragments directly, no local memory
  - padded or swizzled smem
  - The same list applies here.
- **Layout fix:** the 136-B (q8) and 72-B (q4) slots are not 16-B aligned per row, which rules out 16-B `cp.async.cg`
  and TMA. Store a tile of 64 keys as SoA instead: 64×128 B of codes, then 64×4 scales. This also serves item 2 and the
  Quest pages. GUESS: a format bump, with converters for images.
- **Cheap first step:** route `uniform && t == 1` to `attention_kernel<1>` (3 computing warps per 128-thread CTA,
  ~4–5 CTAs/SM). Add kTile 64 and register prefetch of the next tile. GUESS: 1.5–2.5× decode attention before any
  tensor-core work.
- **LeanAttention / stream-K** ([2405.10480](https://arxiv.org/abs/2405.10480)) balances uneven splits. That isn't
  needed here: 8 heads × 128 splits = 1,024 CTAs on 82 SMs.

### 2.2 "Batching the 8 visits"

- **Not possible.** Visit v+1's query depends on visit v's output, through the MoE, attn_res and the cross-pass
  messages. The 3 passes of layers 11 and 17 run in sequence too.
- **What can be batched is query tokens per KV read:**
  - verify blocks (spec decode)
  - several sequences (`-np`)
  - branch reads (NInfer's typed decisions)
- `attention_kernel<8>` already shares tile loads across up to 8 uniform rows, so **verify reads the KV once.**
  - Each warp still does its row's 3 heads serially.
  - A tensor-core version with N = rows × heads makes an 8-token verify cost about the same as a 1-token decode at
    long context (GUESS).

### 2.3 Speculative decoding at long context

- **MagicDec** ([2408.11049](https://arxiv.org/abs/2408.11049)): once KV loading dominates, speculation pays even at
  large batch. Up to 2.51× on Llama-3.1-8B (batch 32–256), drafting with a sparse-KV draft.
- **TriForce** ([2404.11912](https://arxiv.org/abs/2404.11912)): a hierarchy in which the target model with a retrieved
  sparse KV drafts, and a small model drafts for it. 2.31× on A100 at 128K (Llama2-7B-128K); 7.78× in offload mode on
  2×4090.
- **QuantSpec** ([2502.10424](https://arxiv.org/abs/2502.10424)): the draft is the same model with a hierarchical
  4-bit KV.
  - The 8-bit cache is 2⁴·C_U + C_L, so the draft reads the upper nibble plane only and the target reads both. No
    extra memory.
  - Acceptance >90% from 4K to 128K. 1.35–2.49× end-to-end, rising with context.
  - INT4 attention kernel 2.86–2.88× faster than FP16 FA at 64–256K.
  - **Fit:** our q8_0 could be re-encoded that way, giving a q4 view for free (GUESS). But here the draft step still
    pays the full MoE (~8.8 ms), so with the attention fixed it gains little: ~1.1–1.3×.
- **DSpark** (TM's 3-layer drafter, NInfer `--spec dspark`, one request at a time):
  - At short context it lost: llama.cpp 52–68 against 71–73 tok/s, and NInfer gained little at temperature 1.0.
  - It costs +4 KiB/token F16 KV (311K against 425K fit at 8-bit).
  - At ≥500K the verify step is attention-dominated and drafting costs ~1 pass. GUESS: with item 1 in place it should
    win by 1.3–2× at 1M. Measure acceptance at depth first; the drafter's own global KV is read every step, 4 GiB at
    1M F16.
- **Self-speculation with a sparse draft** (item 4 as the draft): draft ≈ base + ~1 ms; verify ≈ 2·base + A_exact.
  - At 968K q8 with item 1 (A ≈ 24 ms), γ = 4 and α = 0.9: ~20 ms/token against 33 ms exact AR, **~1.6×, lossless**
    (GUESS).

### 2.4 Sparse and approximate decode: what fits 8 global caches plus a sink and a gate

Only 8 × 8 = 64 KV heads hold long-range state; the 40 SWA visits are O(1,024) already. Metadata is small, and
selection runs per KV head (union or max over its 3 q heads).

| Method | Idea | Published effect | Fit here (GUESS) |
|---|---|---|---|
| **Quest** [2406.10774](https://arxiv.org/abs/2406.10774) | per-page (16 tokens) channel min/max of K; upper-bound score per page; top-K pages, GPU-resident, O(n) memory | 7.03× self-attention, 2.23× end-to-end at 32K (2K budget); passkey 100K: 88/92/96/100/100% at 256/512/1K/2K/4K budget; LongBench lossless at 1/5–1/10 density; first two layers kept dense | **Best fit.** NoPE beyond 1,024 means the keys carry no position, so the bounds are clean. Compute the bounds on *unrotated* keys (WHT spreads energy and loosens per-channel bounds). Use 64-key pages (= kFarTile) with int8 metadata. Always include the last 1,024 + chunk keys (the biased region). |
| **DuoAttention** [2410.10819](https://arxiv.org/abs/2410.10819) | classify heads as retrieval (full KV) or streaming (sink + recent) by optimization on synthetic data | GQA: 1.67× memory, 1.50× decode, 1.63× prefill; 3.3M context on one A100 with quantization | Good fit: **find global KV heads whose far attention mass is ~0** (a learned sink lets heads "attend to nothing") and turn them into SWA-1024. That saves memory and reads for those heads. Measure per visit and head on long documents (attention mass beyond 1,024 versus sink share). |
| **RetrievalAttention** [2409.10516](https://arxiv.org/abs/2409.10516) | attention-aware ANN over KV in CPU memory (OOD-aware index) | 1–3% of KV accessed; 128K, 8B, one 4090: 0.188 s/token | Poor fit. The KV fits on the GPU, and 8 CPU cores are too slow. |
| **MagicPIG** [2410.16179](https://arxiv.org/abs/2410.16179) | LSH *sampling* (unbiased), tables plus attention on CPU | up to 5× throughput; 54 ms/token on a 4090, Llama-3.1-8B at 96K; argues top-k is biased when attention isn't sparse | Poor fit (CPU-heavy). Its point matters for aggregation tasks (GraphWalks, RULER CWE/FWE). |
| **InfLLM** [2402.04617](https://arxiv.org/abs/2402.04617) | block memory units with representative tokens, offloaded; training-free | runs to 1,024K | Quest-like with coarser representatives; Quest is the simpler path. |
| **ShadowKV** [2410.21465](https://arxiv.org/abs/2410.21465) | low-rank (pre-RoPE) K on GPU, V offloaded to CPU, sparse reconstruction | 6× batch, 3.04× throughput (A100) | Batch-oriented. A variant could free GPU for experts at 1M by moving V (8.5 GiB) to host and fetching only selected pages over PCIe (~140 MB/token ≈ 3 ms at 16K budget). Complex. |
| **RetroInfer** [2505.02922](https://arxiv.org/abs/2505.02922) | "wave index" (clustered, accuracy-bounded) plus GPU/CPU wave buffer | 4.4× over full attention at 120K; 12.2× over sparse baselines at 1M | Relevant only if KV moves to host. |
| **Twilight** [2502.02770](https://arxiv.org/abs/2502.02770), **LServe** [2502.14866](https://arxiv.org/abs/2502.14866) | top-p (adaptive budget) pruning; unified block-sparse prefill + page-sparse decode | — (abstracts not checked tonight) | Adaptive budget is useful at 1M: diffuse heads need more pages. |
| **Trained:** NSA [2502.11089](https://arxiv.org/abs/2502.11089), MoBA [2502.13189](https://arxiv.org/abs/2502.13189), DeepSeek V3.2 DSA | learned selection | — | Not applicable without training. |

**Model-specific points (GUESS):**
- **The sink is a logit, not a token.** There's no BOS sink to pin; still keep page 0 because it's cheap.
  - The sink also bounds the error. The output is Σpᵢvᵢ / (Z + e^sink), so the missing mass matters less when the
    sink dominates.
  - With Quest's per-page logit upper bounds you can *certify* skipping a head's far part when
    Σ_pages 64·exp(UB − m) ≤ ε·(e^sink + near mass). That is a provable-error skip. Quest bounds are loose, so expect
    it to fire rarely; measure.
- **The gate acts after attention and doesn't affect selection.**
  - Budget could be weighted by gate magnitude, since a small gate damps that head's error.
  - Gated attention makes heads sparser and removes attention sinks
    ([Gated Attention, 2505.06708](https://arxiv.org/abs/2505.06708)). That suggests Inkling's global heads may be quite
    selective; measure.
- **GQA:** 3 q heads share one page set. Use the per-page max over the 3 heads' bounds.
- **Looping:** the same physical layers 11 and 17 run 3 times with their own KV. Selection must run per visit; you
  could reuse pass-1 selections as a prior for passes 2–3 (OmniKV-style cross-layer reuse). Unverified.
- **Cost at 1M**, with 64-key pages and int8 min/max:
  - Metadata is 256 B per page per visit-head, about 256 MiB in total and per step.
  - A 16K-key budget per KV head adds 16K × 272 B × 64 ≈ 285 MB.
  - Total ~0.55 GB/step against 16.9 GB dense (30×), ≈ 0.8 ms at 700 GB/s.
  - Add a second level (1,024-key superpages) to cut the metadata read further.

### 2.5 Quality effects of sparse decode (what the literature says)

- **The Sparse Frontier** ([2504.17768](https://arxiv.org/abs/2504.17768)), up to 128K, sparsity up to 0.95:
  - In decode, token-to-page selection tolerates higher sparsity, and longer sequences tolerate more.
  - Degradation is task-dependent: even moderate sparsity hurts some tasks.
- **SCBench** ([2412.10319](https://arxiv.org/abs/2412.10319)), shared-context multi-turn, 8 method classes, 8 models:
  - Sub-O(n)-memory methods (eviction such as SnapKV/H2O) fail in multi-turn.
  - O(n)-memory dynamic sparsity (Quest-like; sparse prefill with full KV) stays robust.
  - **So never evict for 1M-document chat; select dynamically.**
- **Quest:** H2O, TOVA and StreamingLLM collapse on passkey (≤10%) at the same budgets where Quest is at 96–100%.
- **MagicPIG:** top-k is biased when attention is dense. Expect GraphWalks and aggregation tasks to suffer before
  needle tasks.
- **For us:** gate any sparse mode on MRCR 8-needle 256K–1M, which needs the right instance among 8 lookalikes;
  NoLiMa-Hard, with no lexical overlap, exactly what a q·k-bound selection misses; and GraphWalks.

---

## 3. Faster prefill attention on consumer Blackwell sm_120 (question 2)

### 3.1 What sm_120 has

| Feature | sm_120 (GeForce / RTX PRO Blackwell) | Source |
|---|---|---|
| `mma.sync` m16n8k16 F16/BF16, m16n8k32 INT8/FP8 (`kind::f8f6f4`), block-scaled `kind::mxf8f6f4` / `mxf4nvf4` (m16n8k64 for FP4) | yes; PTX 8.7 added sm_120a with `.kind/.block_scale/.scale_vec_size` | [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html), [Lei Mao 5080 bench](https://leimao.github.io/blog/Benchmarking-NVIDIA-Tensor-Core-MMA-Peak-Performances) |
| `cp.async` (Ampere-style), `ldmatrix` | yes. FA2 kernels run unchanged; FA4's sm_120 port uses SM80-era `mma.sync.m16n8k16` | [flash-attn-4-sm120](https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120) |
| TMA (`cp.async.bulk.tensor`) | single-CTA only; no cluster-shared/multicast forms | same; [community wiki](https://0xsero.github.io/blackwell-gpu-wiki/blackwell/sm100-vs-sm120/) |
| `wgmma` | no (Hopper-only `sm_90a`; the FA4-sm120 page says no WGMMA; one wiki claims otherwise, so treat that as wrong) | [flash-attn-4-sm120](https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120) |
| `tcgen05` / TMEM / 2-CTA MMA | no (ptxas rejects them for sm_120a) | [gist](https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739) |
| Shared memory | 128 KB per SM, **99 KB per block**; 48 warps/SM; 32 blocks/SM; 64K regs/SM | [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide) |

### 3.2 Tensor throughput on GeForce Blackwell (dense)

RTX 5080 (GB203, 84 SMs, 2.62 GHz), whitepaper figures as tabulated by
[Lei Mao](https://leimao.github.io/blog/Benchmarking-NVIDIA-Tensor-Core-MMA-Peak-Performances), in TFLOPS/TOPS:

| Type | Accumulate | 5080 | Ratio to F16/FP32-acc | Laptop 5090, 82 SMs at 2.2 GHz (GUESS) |
|---|---|---:|---:|---:|
| FP16/BF16 | FP32 | 112.6 | 1× | ~92 |
| FP16 | FP16 | 225.1 | 2× | ~185 |
| FP8 (`f8f6f4`) | FP32 | 225.1 | 2× | ~185 |
| FP8 | FP16 | 450.2 | 4× | ~370 |
| INT8 | INT32 | 450.2 | 4× | ~370 |
| FP4 block-scaled m16n8k64 | FP32 | 900.4 (measured 923–933) | 8× | ~740 |
| FP4 via `f8f6f4` m16n8k32 | FP32 | measured 238.5 (FP8 rate) | 2× | — |

- **The half-rate FP32 accumulate is GeForce-specific:**
  - Desktop 5090 spec: FP16 dense 209.5 (FP32-acc) / 419 (FP16-acc)
    ([NVIDIA forum](https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543)).
  - Measured GEMMs run ~10% over spec because of boost clocks
    ([forum](https://forums.developer.nvidia.com/t/rtx-5090-specs-fp16-tensor-tflops-is-ambiguous/351063)).
- **What attention kernels reach on a desktop 5090:**
  - FA2 ≈ 207–212 TOPS, i.e. ≈ the FP32-acc spec peak (SageAttention3
    [2505.11594](https://arxiv.org/abs/2505.11594); [SageAttention README](https://github.com/thu-ml/SageAttention)).
  - SageAttention2 (INT8 QK + FP8 PV) 560 TOPS (2.7×). SageAttention3 (NVFP4 both GEMMs) 1,038 TOPS (5×); its authors
    still recommend SageAttention2 where precision matters.
- **FP8 accumulator caveat:** on Ada/Hopper the "FP32" accumulator of FP8 mma is really FP22 (13-bit mantissa).
  SageAttention2 accumulates per 64-key tile and then adds into FP32 ([2411.10958](https://arxiv.org/html/2411.10958)).
  - GUESS: assume the same on sm_120 until tested.
- **FA4 on sm_12x:** the FA4 sm_120 port ran within 4–10% of FA2 (one DGX Spark sm_121 table); split-KV is clamped to 1
  on SM12x. FA3 is Hopper-only.
  - The FA4 paper's tricks (software exp2, conditional rescaling, [2603.05451](https://arxiv.org/html/2603.05451))
    target B200's 8,192 MAC/clk/SM. Here tensor is 256 MAC/clk/SM at FP32-acc and MUFU is 16/clk/SM, so exp is not the
    bottleneck (≈64 clk of exp2 against ≈1,000 clk of MMA per 96×64 tile).
- **Conclusion: on sm_120 the ceiling is an FA2-class mma.sync kernel**, plus lower-precision GEMMs
  (INT8/FP8/FP4). TMA, warp specialization and FA4-style tricks buy little.

### 3.3 Our far kernel against FA2

**Ours** (`patch_ninfer_far.py`):
- CTA = 32 chunk rows × 3 heads = 96 rows, 6 warps × **16 rows each**, 64-key tiles.
- Synchronous global → dequant → smem for both K and V, then `__syncthreads`.
- K B-fragments come from 2 × 32-bit `ld.shared` per mma (no ldmatrix); V uses `ldmatrix.x4.trans`.
- Q is in registers, with the 2^15 P scale.
- ~34.8 KB static smem, ~2 CTAs/SM.

**FA2 for d=128** on sm8x:
- 128×32 (non-causal) or 64×64 (causal) tiles, 4 warps, **each warp 16×(kBlockM/64) rows**: with kBlockM 128 each warp
  covers 2 m-tiles, so B fragments are reused twice ([kernel_traits.h](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/kernel_traits.h)).
- Swizzled smem, `SM80_CP_ASYNC_CACHEGLOBAL<uint128>`, `ldmatrix` x4 for K and `.trans` for V.
- K(j+1) is prefetched with cp.async while PV(j) runs, and V(j) while QKᵀ(j) runs (separate K and V buffers, no full
  double buffer).

**Plan (GUESS on gains):**
1. **FA2 structure.** 64 chunk rows × 3 heads = 192 rows over 6 warps of 32 rows, or 4 warps × 48; keep accumulators
   ≤ ~128 regs per thread. Q fragments loaded from smem per k-step rather than held (FA2 keeps `Is_Q_in_regs=false`)
   to make room. cp.async K/V prefetch interleaved as in FA2. With q8/q4, **cp.async the raw codes** (8.5 KB per
   64-key q8 tile) and dequantize smem → registers while building fragments, so the global load is never exposed.
   Needs the SoA tile layout (2.1) for 16-B copies. Expected 1.3–1.5× (from ~60% to ~80–85% of peak).
2. **INT8 QKᵀ** on q8_0 keys: `m16n8k32.s8`, one MMA per q8_0 block, ldmatrix on int8 rows works as is.
   - Q is quantized per (row, head, 32-dim block); this is SageAttention's per-block/per-thread granularity. 4× the rate
     of F16/FP32-acc. QKᵀ becomes ~25–30% of its current time, so ~1.5× on the MMA-bound part, ~1.8–2× total with (1).
   - **SageAttention's "smooth K"** (subtract a per-head mean key) is exact for softmax *only if the sink logit is
     shifted too*: s′ᵢ = q·(kᵢ − μ) and sink′ = sink − q·μ, or add q·μ back.
   - Our keys are already quantized, so smoothing would need μ fixed at write time (a calibration constant per visit and
     head). Probably not needed: the keys are L2-clipped.
   - For q4 keys: unpack nibbles to int8 in registers (`prmt`/`lop3`), then the same MMA.
3. **Keep PV in F16 × F16 with FP32 accumulation and the 2^15 P scale. Do not use FP8 P or FP16-accumulate PV at 1M:**
   - E4M3 (max 448) flushes P below ~4.4e-6 of the row max; summed over ~10⁶ diffuse keys that is the same mass loss
     our F16-subnormal bug caused (which broke 694K retrieval).
   - FP16 accumulate overflows with the 2^15 scale; P·V partial sums over 64 keys need a scale ≤ 2^6.
   - FA3-FP8 dropped InfiniteBench Retr.KV from 7.0 to 0.4 on Llama-3-262K, while SageAttention2 kept 6.6
     ([2411.10958](https://arxiv.org/html/2411.10958), Table 14).
4. **Bigger prompt chunk** (NInfer caps it at 4,096) to halve the per-chunk expert streaming when experts live in host
   RAM (GUESS: ~0.3 s/chunk of H2D at 1M).
5. **Near keys:** the 1,024 biased keys plus the chunk still run on the scalar kernel, along with all 40 SWA visits.
   That is ~58K key-visits per token: small at 1M, ~10–15% of prefill at short context (GUESS). A tensor-core version
   adds the bias on accumulator fragments (gather r·P[:, d] per row and key), ALiBi-like.

**Estimated result (GUESS):** far attention ~60 → ~110–130 TFLOPS-equivalent. **968K: 20.7 → ~13–15 min; 387K:
1,445 → ~2,000 tok/s.**

### 3.4 Lossy block-sparse prefill (optional "fast read" mode)

- **MInference** ([2407.02490](https://arxiv.org/abs/2407.02490)): per-head A-shape, vertical-slash or block-sparse
  patterns; up to 10× prefill at 1M on A100; RULER and NIAH maintained on LLaMA-3-1M and GLM4-1M.
- **XAttention** ([2503.16428](https://arxiv.org/abs/2503.16428)): antidiagonal block scoring; up to 13.5× attention.
- **Both keep the full KV,** which is SCBench's robust class (O(n) memory, sub-quadratic prefill).
- GUESS for us: NoPE beyond 1,024 means no slash lines in the far region; expect vertical (token-specific) and block
  patterns. Apply it only to the far part of the 8 global visits.
  - A 3–5× cut in far FLOPs would bring a 968K read to ~8–10 min.
  - Gate it on MRCR, GraphWalks and LongBench v2.

---

## 4. KV compression beyond q8/q4 (question 3)

**Our own evidence is the strongest:**
- Mean NLL at a 196K window: F16 2.19247, 8-bit 2.19234, 4-bit+WHT 2.19444 (+0.09%; +0.05% at 32K).
- 4-bit without rotation costs about twice the 4-bit loss (+0.095% against +0.051% at 32K).
- Hard retrieval is 6/6 for both. 968K is exact at 8-bit and at 4-bit.

| Method | Key idea | Evidence | Long context (≥128K)? | Take for us (GUESS) |
|---|---|---|---|---|
| **KIVI** [2402.02750](https://arxiv.org/abs/2402.02750) | keys per-channel, values per-token, 2-bit, full-precision recent window | 2.6× less peak memory, 2.35–3.47× throughput, quality near FP16 (Llama, Falcon, Mistral) | LongBench-scale only | Per-channel K needs token groups plus an F16 residual window. Our WHT already handles channel outliers; little left to gain at 4-bit. |
| **KVQuant** [2401.18079](https://arxiv.org/abs/2401.18079) | per-channel pre-RoPE K, non-uniform per-layer datatypes, dense-and-sparse outliers | <0.1 PPL at 3-bit; LLaMA-7B at 1M on one A100, 10M on 8 GPUs; 1.7× kernels | yes (1M served; quality mostly PPL) | If we ever need 3-bit keys: non-uniform codebook (like NInfer's opt-in Lloyd-Max `rk4v4` for other families) plus ~1% sparse outliers. |
| **QuaRot** [2404.00456](https://arxiv.org/abs/2404.00456) / **SpinQuant** [2405.16406](https://arxiv.org/abs/2405.16406) | Hadamard (random) or learned rotations make 4-bit KV close to lossless | W4A4KV4 results | no | We already do WHT. Learned rotations mostly help weights and activations; small gain for KV only. |
| **TurboQuant** [2504.19874](https://arxiv.org/abs/2504.19874) | random rotation + per-coordinate optimal scalar quantizer + 1-bit QJL residual for unbiased inner products | quality-neutral at 3.5 bits/channel, marginal loss at 2.5 | not in abstract | Path to ~3.5 bits (≈7 KiB/token, 1M = 7 GiB) when >1M or bigger expert caches matter. |
| **KVTuner** [2502.04420](https://arxiv.org/abs/2502.04420) | layer-wise K/V precision pairs; **keys matter more than values** | nearly lossless 3.25-bit (Llama-3.1-8B), 4.0-bit for sensitive Qwen2.5-7B; +21% throughput over KIVI-KV8 | no | Do **K8V4** (13 KiB/token; 1M = 13 GiB, frees ~4 GiB for experts). Then a per-visit/per-head sensitivity sweep (some visits 4-bit, others 8-bit). |
| **NVFP4 KV** ([NVIDIA blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)) | E2M1, block 16, E4M3 scales; dequantized to FP8 before the math | ~50% of FP8 memory; Qwen3-480B: RULER 64K ~94.6 against ~95.5 FP8 and ~95.6 FP16 (≈1 pt); MMLU-Pro −0.8 | 64K | Same bytes as our q4 (4.5 bits); no gain unless prefill uses FP4 MMA (risky, see 3.3). |
| **BitDecoding-FP4** [2611.09825](https://arxiv.org/abs/2611.09825) | native FP4 KV decode on FP4 tensor cores; smoothing + Hadamard + scale search | within 0.5 pt of BF16 (NVFP4), 1 pt (MXFP4); 2.4–3.0× serving throughput on B300 | per search snippet: LongBench Pro, MRCR, RULER-NIAH (unverified) | Confirms that rotation plus 4-bit holds on long-context suites. |
| **UltraQuant** [2606.20474](https://arxiv.org/abs/2606.20474) | asymmetric K/V, WHT, FP8 queries, FP4 KV, UE8M0 scales; QJL dropped | matches or beats FP8 KV at half the bytes (AMD, agent traces) | "long prefixes" | Same direction as ours (WHT 4-bit); QJL not worth it. |
| **SKVQ** [2405.06219](https://arxiv.org/abs/2405.06219), **IntactKV** [2403.01241](https://arxiv.org/abs/2403.01241) | keep a recent window or pivot tokens in full precision | — | — | Keep the **last 1,024 global tokens in F16** (32 MiB); the biased, most-attended region. |
| **Benchmarks:** [2407.01527](https://arxiv.org/abs/2407.01527) (10+ methods, 65 settings), SCBench | quantization against eviction | quantization is the robust family; eviction hurts multi-turn | — | Stay with quantization plus dynamic selection; no eviction. |

**Experiments to run** (cheap, with the existing `ninfer-perplexity` at a 196K window plus `hard_needles.sh` at 500K/968K):
1. **K8V4 and K4V8.** Which half carries the +0.09%? Prediction: K.
2. **q4 with the recent 1,024 in F16.**
3. **Per-visit sensitivity:** q4 on one visit at a time, the rest q8, to find which of the 8 visits are tolerant.
4. **Decode speed:** after item 1, q4 should decode ~1.5× faster than q8 at 968K (47 against 31 tok/s, GUESS). That
   makes 4-bit (or K8V4) the 1M speed choice and q8 the quality choice.

---

## 5. Multi-turn use of a 1M document (question 4)

### 5.1 What NInfer does for Inkling today (from `docs/inkling2.md`, `docs/serving.md`)

- **Reuse points:**
  - A sequence keeps its state when its request ends, plus a checkpoint of its SWA rings **where the last user turn
    closes**.
  - Before another request takes the sequence, its state goes to a **pinned-host image** (`--host-cache-mib`, 8 GiB
    by default, LRU).
  - So do states at the end of the **leading system messages, tool declarations, or a declared cache boundary**
    (Anthropic-style `cache_control`, and an automatic boundary on the OpenAI endpoints).
  - Repeated prefixes are also discovered and published after a second sighting.
- **A prompt resumes only where a state was kept, not at an arbitrary common prefix.** Hence our observation: a new
  question appended to the same long user message is read in full.
- **Missing for Inkling:** the shared paged KV pool, the **disk tier** (`--disk-kv-path`) and **session slots**
  (`--slot-save-path`). The hybrid 64-token-block cache and `--prefix-cache-file` are Qwen-family only.
- **What an image holds:** every visit's state. That is the 8 global KV rows up to its length, the 40 SWA rings
  (only the last 1,024 positions are needed: 40 × 1,024 × 4 KiB = 160 MiB at F16; the live ring is 1,024 + chunk,
  rounded to 256), and conv histories (3.7 MiB).

### 5.2 Designs elsewhere

- **vLLM APC:** hash-addressed blocks. Hybrid models need the SWA/recurrent state at the hit point.
- **SGLang RadixAttention** ([2312.07104](https://arxiv.org/abs/2312.07104)) and
  **HiCache** ([LMSYS blog](https://lmsys.org/blog/2025-09-10-sglang-hicache)): GPU → host → disk/remote tiers
  (Mooncake, 3FS, NIXL, local file), with prefetch on a storage hit.
- **LMCache** ([2510.09665](https://arxiv.org/abs/2510.09665)): CPU/disk/remote KV layer for vLLM and SGLang, up to
  15× throughput on multi-round QA and document analysis.
- **CacheGen** ([2310.07240](https://arxiv.org/abs/2310.07240)): an encoder that makes KV bitstreams 3.5–4.3× smaller
  for transfer. Lossy relative to our cache, so outputs change; plain zstd on q8 codes may give ~5–15% (GUESS).
- **llama.cpp** ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)):
  - `--ctx-checkpoints` (32 per slot) with `--checkpoint-min-step` 8192, i.e. **periodic SWA/recurrent checkpoints
    during long prompts**, so a divergence re-reads ≤8K tokens.
  - `--cache-ram` (8 GiB host prompt cache, [PR 16391](https://github.com/ggml-org/llama.cpp/pull/16391)).
  - `POST /slots/{id}?action=save|restore` with `--slot-save-path`.

### 5.3 Costs at 17 KiB/token (q8) and 9 KiB/token (q4)

- **Assumptions:**
  - Host-to-device runs at 25–55 GB/s: NInfer's docs measured 56–57 GB/s pinned H2D on PCIe 5.0 server cards; this
    is a Gen5 x16 laptop part.
  - The disk reads at **~110 MB/s** (the cold model load); NVMe would be ~3 GB/s.
  - Re-prefill speeds are ours (1M unit).

| Context | Image q8 / q4 | Host RAM fit (23 GB free beside 13.1 GiB pinned experts) | Restore from host | Restore from disk at 110 MB/s | Re-read |
|---|---|---|---:|---:|---:|
| 128K | 2.1 / 1.1 GiB (+0.16 GiB rings) | yes | ~0.05–0.1 s | ~21 / 11 s | ~72 s |
| 387K | 6.4 / 3.4 GiB | yes | ~0.15–0.3 s | ~63 / 33 s | ~4.7 min |
| 512K | 8.5 / 4.5 GiB | **no at the default 8 GiB** | ~0.2–0.4 s | ~83 / 44 s | ~7 min |
| 968K | 16.1 / 8.5 GiB | only with `--host-cache-mib` ≈ 18–19 GiB | ~0.35–0.7 s | ~2.6 / 1.4 min | ~20.7 min |

### 5.4 Recommended design (GUESS on the engine work)

1. **Now, no code:**
   - Put the document in a **leading system message**, or as its own message followed by an assistant
     acknowledgement, or send `cache_control` (Anthropic endpoint) on the document block. The image then lands at the
     document's end and every new question costs only its own tokens.
   - Raise **`--host-cache-mib` to ~19,000** on the 1M unit: 48 GB container, 13.1 GiB pinned experts, 23 GB available
     now.
   - Document the client pattern in the README and panel.
2. **Engine:**
   - **Periodic ring checkpoints during long prompts:** every 32–64K tokens, keep the last 4 plus one at the end of
     every message. At 160 MiB each in host RAM that bounds a mid-message divergence to ≤32–64K re-read tokens.
   - Write-through: copy each prefill chunk's KV to host as it is produced (34 MiB/chunk at q8, ~1 ms of D2H per
     ~2.6 s chunk), so an eviction is free.
3. **Persistence:** port the slot/disk tier to Inkling, so images survive restarts and LRU (NInfer's Qwen slots
   checksum and verify the artifact, KV dtype and drafter). If the Proxmox host has NVMe, bind-mount it: 110 MB/s turns
   a 1M restore into minutes, NVMe into seconds.
4. **SCBench's lesson:** keep the whole document's KV (O(n)). Any query-agnostic compression made at document time
   will fail later questions.

---

## 6. Long-context evals we can run locally (question 5)

**Harness:** **NeMo-Skills** covers ruler, ruler2, **mrcr**, **graphwalks**, aalcr, **longbench-v2** and longcodebench in
one tool ([docs](https://nvidia-nemo.github.io/Skills/evaluation/long-context/)). It runs against an existing endpoint
without a cluster ([basics](https://nvidia-nemo.github.io/Skills/basics/)):

```bash
pip install git+https://github.com/NVIDIA-NeMo/Skills   # in a venv on a client box, not our container
ns prepare_data mrcr graphwalks longbench-v2            # check `ns prepare_data --help` per benchmark
ns eval --server_type=openai --server_address=http://<host>:8080/v1 --model=inkling2-mini \
  --benchmarks=mrcr,graphwalks --output_dir=./ns-long ++inference.temperature=1.0 ++inference.tokens_to_generate=16384
# RULERv2: branch chsieh/ruler2; prepare with --tokenizer_path=<local Inkling tokenizer dir> --max_seq_length=131072|262144|524288
```

| Benchmark | Get it | Length | Size | Grading | Notes / cost on our box (GUESS) |
|---|---|---|---|---|---|
| **MRCR** (openai/mrcr; what model cards call "MRCR v2 (8-needle)", TM 46.4 at 256–512K) | [HF openai/mrcr](https://huggingface.co/datasets/openai/mrcr): `8needle/8needle_{0,1}.parquet` (192 + 269 MB), also 2- and 4-needle | bins 4K–8K … (512K, 1M] (the card's code counts with o200k) | 100 per bin per needle count | the answer must start with `random_string_to_prepend`, then `SequenceMatcher.ratio` | Multi-turn conversation in `prompt` (JSON): post `messages` as is. ~5.5 min per 256–512K sample, so **30 samples ≈ 2.7 h**; the 512K–1M bin is ~16 min per sample, so 20 ≈ 5 h. GUESS: Inkling's 200K vocabulary may be o200k-like, so the bins map closely; check the token counts. |
| **GraphWalks** (TM BFS 256K 69.7) | [HF openai/graphwalks](https://huggingface.co/datasets/openai/graphwalks): `graphwalks_128k_and_shorter.parquet`, `graphwalks_256k_to_1mil.parquet` (297 MB) | to ~1.75M chars | 1,150 rows; bfs/parents | parse the last line `Final Answer: [...]`, set F1 | The 27 Feb 2026 fix (root-node bug, BFS wording) is in the current files. Run BFS at 256K to match TM. |
| **LongBench v2** (TM 66.9) | [THUDM/LongBench](https://github.com/THUDM/LongBench) + [HF THUDM/LongBench-v2](https://huggingface.co/datasets/THUDM/LongBench-v2) | 8K–2M words (short/medium/long) | 503 MCQ | letter extraction | `pred.py`: set `URL`; add the model to `config/model2maxlen.json` (e.g. 1,000,000 minus output; middle truncation) and `model2path` (local tokenizer); `--cot` or not; raise `max_new_tokens` (thinking). Short+medium ≈ 7 h; 25 random "long" ≈ 6 h. |
| **RULER** | [NVIDIA/RULER](https://github.com/NVIDIA/RULER); the old pipeline is deprecated, use the `rulerv1-ns`/`rulerv2-ns` branches (NeMo-Skills) | configurable (generated with our tokenizer) | 13 tasks | per-task metrics | v1 is near-saturated for strong models; v2 is harder. 5–10 samples per task at 128K/512K. |
| **NoLiMa** / NoLiMa-Hard | [adobe-research/NoLiMa](https://github.com/adobe-research/NoLiMa), [HF amodaresi/NoLiMa](https://huggingface.co/datasets/amodaresi/NoLiMa) | 1K–32K (64/128K for a few) | needle sets incl. CoT, distractors | exact match | **Cheap and the best detector for sparse-attention loss** (no literal overlap). API model config with `tokenizer_type`/`tokenizer_model`, then `run_tests.sh`. |
| **BABILong** | [HF RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong) | 0K … 128K, 256K, 512K, **1M** configs | 100 per qa task | exact answer | Cheap 1M reasoning-in-haystack: qa1–qa3 × 10 samples at 1M ≈ 10 h, so do 3–5 samples. |
| (optional) HELMET [2410.02694](https://arxiv.org/abs/2410.02694) | princeton-nlp/HELMET | ≤128K | many | mixed | Broad but ≤128K. |

**Practical notes:**
- Use the serving config. Record `reasoning_effort` (TM's settings aren't published). Use "catalog number"-style
  needles only in our own tests.
- Cap `max_tokens`, because of reasoning loops.
- Prefix caching doesn't help across samples (each is a new document); NeMo-Skills runs requests in parallel, so
  set one job (single sequence).

---

## 7. Sources (accessed 21–22 Nov 2026)

**Our data and code**
- the container's own README; repo `inkling-repo/README.md` and `results/README.md`
  (387K/968K speeds; DSpark; fits)
- NInfer-all source on our container: `src/models/inkling2/kernels.cu` (attention_kernel, far kernel, launcher),
  `executor.cpp` (splits, verify path), `docs/inkling2.md`, `docs/serving.md`, `docs/cli.md`, `docs/flint.md`

**Decode, sparse and speculative**
- FlashDecoding: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
- FlashInfer: https://arxiv.org/abs/2501.01005; https://docs.flashinfer.ai/api/attention.html
- PyTorch INT4 GQA decoding: https://pytorch.org/blog/int4-decoding/
- LeanAttention: https://arxiv.org/abs/2405.10480
- Quest: https://arxiv.org/abs/2406.10774
- DuoAttention: https://arxiv.org/abs/2410.10819
- RetrievalAttention: https://arxiv.org/abs/2409.10516
- MagicPIG: https://arxiv.org/abs/2410.16179
- InfLLM: https://arxiv.org/abs/2402.04617
- ShadowKV: https://arxiv.org/abs/2410.21465
- RetroInfer: https://arxiv.org/abs/2505.02922
- Twilight: https://arxiv.org/abs/2502.02770
- LServe: https://arxiv.org/abs/2502.14866
- NSA: https://arxiv.org/abs/2502.11089
- MoBA: https://arxiv.org/abs/2502.13189
- TriForce: https://arxiv.org/abs/2404.11912
- MagicDec: https://arxiv.org/abs/2408.11049
- QuantSpec: https://arxiv.org/abs/2502.10424
- Sparse Frontier: https://arxiv.org/abs/2504.17768
- SCBench: https://arxiv.org/abs/2412.10319
- Gated Attention: https://arxiv.org/abs/2505.06708
- Kinetics: https://arxiv.org/abs/2506.05333

**Prefill and sm_120**
- FA2 code: https://github.com/Dao-AILab/flash-attention (`flash_fwd_launch_template.h`, `kernel_traits.h`)
- FA4 paper: https://arxiv.org/abs/2603.05451
- FA4 sm120 port: https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120
- SageAttention2: https://arxiv.org/abs/2411.10958
- SageAttention2++: https://arxiv.org/abs/2505.21136
- SageAttention3: https://arxiv.org/abs/2505.11594
- SageAttention code: https://github.com/thu-ml/SageAttention
- Blackwell tuning guide: https://docs.nvidia.com/cuda/blackwell-tuning-guide
- PTX ISA 8.7: https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html
- Lei Mao, 5080 MMA benchmark: https://leimao.github.io/blog/Benchmarking-NVIDIA-Tensor-Core-MMA-Peak-Performances
- NVIDIA forum threads 350543 and 351063
- MInference: https://arxiv.org/abs/2407.02490
- XAttention: https://arxiv.org/abs/2503.16428

**KV compression**
- KIVI: https://arxiv.org/abs/2402.02750
- KVQuant: https://arxiv.org/abs/2401.18079
- QuaRot: https://arxiv.org/abs/2404.00456
- SpinQuant: https://arxiv.org/abs/2405.16406
- TurboQuant: https://arxiv.org/abs/2504.19874
- KVTuner: https://arxiv.org/abs/2502.04420
- NVFP4 KV blog: https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/
- BitDecoding-FP4: https://arxiv.org/abs/2611.09825
- UltraQuant: https://arxiv.org/abs/2606.20474
- SKVQ: https://arxiv.org/abs/2405.06219
- IntactKV: https://arxiv.org/abs/2403.01241
- KV compression benchmark: https://arxiv.org/abs/2407.01527

**Prefix reuse**
- SGLang (RadixAttention): https://arxiv.org/abs/2312.07104
- SGLang HiCache: https://lmsys.org/blog/2025-09-10-sglang-hicache
- LMCache: https://arxiv.org/abs/2510.09665
- CacheGen: https://arxiv.org/abs/2310.07240
- llama.cpp server README and PR 16391 (`--cache-ram`), PR 15293 (ctx checkpoints)

**Evals**
- MRCR: https://huggingface.co/datasets/openai/mrcr (Michelangelo: https://arxiv.org/abs/2409.12640)
- GraphWalks: https://huggingface.co/datasets/openai/graphwalks
- RULER: https://github.com/NVIDIA/RULER (https://arxiv.org/abs/2404.06654)
- NoLiMa: https://github.com/adobe-research/NoLiMa
- LongBench v2: https://github.com/THUDM/LongBench (https://arxiv.org/abs/2412.15204)
- BABILong: https://huggingface.co/datasets/RMT-team/babilong
- NeMo-Skills: https://nvidia-nemo.github.io/Skills/
- TM model card: https://huggingface.co/thinkingmachines/Inkling-2-Mini (MRCR v2 8-needle 256–512K 46.4, GraphWalks
  BFS 256K 69.7, LongBench v2 66.9)
