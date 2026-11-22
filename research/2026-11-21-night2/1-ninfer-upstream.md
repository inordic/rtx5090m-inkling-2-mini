# NInfer-all upstream check for Inkling 2 (night 2)

Snapshot: **21 Nov 2026, 21:24 UTC**. Primary sources only: the GitHub API (`gh`), a blobless clone of
`iamwavecut/ninfer-all` at master `8c6eed17e44e`, PR #393 fetched as `pull/393/head`, and the lineage repos'
commits/PRs. Anything marked **GUESS** is my inference (often from reading code), not a statement in a source.
All times UTC (the repo's commit dates are +01:00; converted here).

Our base: release tag `2026-11-21.2` = merge `395ce8b85627` (commit time **08:48:35 UTC**; the user notes say
09:41, which is probably the .2 release publish time. GitHub keeps only the latest release object
(`.github/scripts/prune-native-releases.py`); tags `.1`–`.4` remain).

---

## 0. Short version

- **Master after our base (4 Inkling commits + 1 README commit):** new artifacts and formats only: Q8_0 vision
  towers, MXFP4 expert banks re-encoded as Q8_0, BF16 matrices/experts (UD-Q8_K_XL), and a fix for expert-parallel
  input sizing. **Nothing touches KV storage, prompt attention, decode splits or long context.** None of our four
  patches is obsoleted. Rebase risk: textual conflicts in `executor.cpp`/`kernels.cu`/`kernels.h` (#391 adds
  +169/−50 and +118 lines there).
- **Open PR #393 (volkermauel, 18:07 UTC):** `--kv-dtype rk8v4|rk4v4` for Inkling's 8 full-attention visits.
  It overlaps directly with our patch (a), uses denser codes than our 8-bit (int8 keys + **int4 values**, 12.8
  KiB/token, against our 17), but is unrotated and was tested only on short text (13K-token KL, 8×32K/8×128K
  throughput). No linked Issue, no maintainer comment yet.
- **Lineage:** `ashalliants/ninfer-3090` has its **own, separate Inkling implementation** (FP32/BF16 program,
  V100-first) with today's split-decode attention (#553, merged 20:47), tensor-core prefill (#554, open), and a
  256K-context fit (#555, open). It is the same ideas as our (b) and (c), in another codebase, so it cannot be
  cherry-picked. `Neroued/ninfer` (last push 18 Nov), `Don-Chad/ninfer-3090` (31 Oct) and
  `MirkoCovizzi/ninfer-rtx5090-mobile` (4 Oct) have no Inkling work. Infernix has only a design doc.
- **No public report anywhere of Inkling past ~100K tokens** except ours. Upstream's published Inkling
  measurements stop at 10,000 tokens.
- **The decode gap to the desktop 5090 (182 tok/s) is the hardware.** The same-die RTX PRO 4500 Blackwell
  (82 SMs, 200 W) measured 125.5 tok/s upstream (165 W Server Edition: 112.4). Our 112–122 tok/s with host
  experts sits right there.

---

## 1. Inkling changes after `395ce8b85627` (Q1)

### 1.1 iamwavecut/ninfer-all master, commits and releases

| UTC time (21 Nov) | Item | What it changes | Overlap with our patches |
|---|---|---|---|
| 11:28:07 / merge 11:28:33 | [`878d4fa7`](https://github.com/iamwavecut/ninfer-all/commit/878d4fa7) via [PR #389](https://github.com/iamwavecut/ninfer-all/pull/389), **tag `2026-11-21.3`** = `7fcbbb13` | Q8_0 mmproj vision towers (GGUF matrix decoded to BF16 rows, then cuBLAS), IsValorum APEX-I MiniPlus V2.1 artifact. Files: `vision.cpp/.h`, `model.cpp` (+3/−1), `tools/convert/inkling2.py`, docs. Worst row cosine 0.999283 (Q8_0) vs 0.999172 (BF16). | None. Caveat: the Hub UD-IQ4_XS artifact moves to the Q8_0 tower, and **builds before .3 refuse that tower** (PR text). It does not affect our own UD-Q4_K_XL conversion. |
| 12:21:01 / merge 12:21:29 | [`8796cd7a`](https://github.com/iamwavecut/ninfer-all/commit/8796cd7a) via [PR #390](https://github.com/iamwavecut/ninfer-all/pull/390) | Converter only: MXFP4 expert banks re-encoded exactly as Q8_0 (`gguf_blocks.py`: `mxfp4_as_q8_0`); UD-IQ1_M / UD-Q2_K_XL / UD-Q3_K_XL artifacts. PR states the runtime is unchanged and that "the expert products have no MXFP4 kernel". | None (our UD-Q4_K_XL converted with .2, so it has no MXFP4 bank). |
| 13:15:39 | [`7bc57a46`](https://github.com/iamwavecut/ninfer-all/commit/7bc57a46) via [PR #391](https://github.com/iamwavecut/ninfer-all/pull/391) | BF16 matrices and experts (UD-Q8_K_XL, 23.7 GB). Executor: a model with any BF16 matrix runs every call on BF16 rows; new `kernels::bf16_expert_rows`; loader takes BF16 expert banks. Files: `executor.cpp` +169/−50, `kernels.cu` +118, `kernels.h` +15, `model.cpp`. | No functional overlap. **Textual conflicts likely** with our executor/kernels edits. |
| 13:18:28 / merge 13:18:34 | [`ac13586b`](https://github.com/iamwavecut/ninfer-all/commit/ac13586b) (in #391), **tag `2026-11-21.4`** = `bd8195f4`, release published 14:14:47 | Fix: the expert-parallel input pack is sized by the call's form (q8_1 vs BF16). | Only `--tensor-parallel`. Not us. |
| 15:07:45 | [`8c6eed17`](https://github.com/iamwavecut/ninfer-all/commit/8c6eed17) | README tables: rows by bits per weight, one Drafting column. | None. |

- [Release 2026-11-21.4](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-11-21.4) notes contain
  packaging only (Debian/Windows, CUDA 12.9 / 13.4 / dual). No unmerged dev branches touch Inkling: the only
  other remote branch is `dev/expert-miss-copy-kernel` (Qwen, WDDM).
- `docs/inkling2.md` on master still says (line ~99): *"Not built for this family: the quantized `--kv-dtype`
  formats (the KV cache is F16, `bf16` or `fp16`) … DSpark drafts for one request at a time"*. The published
  NInfer artifacts are UD-IQ1_M, UD-Q2_K_XL, MiniPlus, UD-Q3_K_XL, UD-IQ4_XS and UD-Q8_K_XL. **UD-Q4_K_XL (ours)
  is not among them**, so upstream has never measured it.

### 1.2 Open PR #393: quantized KV for Inkling (direct overlap with our (a))

[PR #393](https://github.com/iamwavecut/ninfer-all/pull/393), `volkermauel:inkling2-quant-kv`, head
`f66e789eda91`. It was opened 18:07:39 and has 9 commits (15:51–17:37). It is mergeable into master, with
+959/−39 over 16 files. As of 21:24 it has **0 comments and 0 reviews**. The "Related Issue" is empty, which
goes against CONTRIBUTING's Issue-first rule.

- **Formats.** `--kv-dtype rk8v4` stores int8-G64 keys and packed int4-G32 values; `rk4v4` stores Lloyd-Max
  4-bit keys with the same values. Only the 8 full-attention visits are quantized. The windowed rings,
  convolution histories, sinks, depth-mix states and the DSpark drafter's caches stay F16/FP32. **No Hadamard
  rotation** ("the plan's conservative default: Inkling 2's Q/K are L2-clipped").
- **Size.** About 12.8 and 8.75 KiB/token in its docs diff (its body says "~11.7 KiB/token" for rk4v4,
  which does not match), against F16's 32. **Ours:** 8-bit is 17 KiB/token (17.9 GB at 1M, from our README).
  4-bit q4_0+WHT is about 9 KiB/token (**GUESS** from the q4_0 layout).
- **Mechanics.** It adds `kv_format.h/.cpp`, `kv_codec.cuh` and `kv_planes.h/.cu`. `kv_post` writes F16 rows to
  a staging scratch (`row_slots`), `kv_store` encodes one warp per (row, head), and the **existing scalar
  attention tile loader** decodes 8-value chunks from the planes (`kernels.cu` around line 820). It includes
  format-aware host prefix images (`image_bytes`/`copy_image`), a KV estimate that counts plane bytes, and a
  gate change in `inkling2_core.cpp`.
- **Tests.** `ninfer_inkling2_kv_planes_test` has 20 cases: round trip, and attention against an FP64 oracle
  for decode at splits 1 and 9, verification rows, a prompt chunk after 600, and branches. The existing
  inkling2/gemma4 tests pass.
- **Quality.** Mean KL is 0.017 nats (rk8v4) and 0.015 (rk4v4) over the union of top-20 logprobs. Corpus NLL
  over 13,370 tokens is 1.61046 (−0.22%) and 1.61532 (+0.08%) against bf16's 1.61399. **No long-context quality
  data.**
- **Speed (RTX 5090 + RTX 3090, CUDA 13.1).** At 8×32768: 161/380/473 tok/s at concurrency 1/4/8 (bf16:
  163/384/471). At 8×131072 with rk4v4: 139.8 @1 and 473.7 @8 (**GUESS**: short prompts in 128K slots, not
  filled contexts).
- **Relation to us.**
  - It covers the same feature as our (a) under upstream-style option names. It does **not** cover our
    tensor-core far-key prompt attention (b), splits (c) or the P-underflow fix (d).
  - If it merges, our TC prompt kernel must read its code/scale planes instead of our layout. Its decode path
    reads planes inside the same scalar kernel our split override feeds, so (c) composes.
  - Our evidence complements it. 8-bit is "free in NLL even at 196K windows" and 4-bit+WHT costs +0.09% there.
    We also have exact retrieval at 968K. This is exactly the long-context evidence the PR lacks.

### 1.3 Issues touching Inkling (ninfer-all)

| # | Opened | State | Content |
|---|---|---|---|
| [#383](https://github.com/iamwavecut/ninfer-all/issues/383) | 20 Nov 22:46 | closed 21 Nov 01:00 | Model request; maintainer: "Already working on it". |
| [#392](https://github.com/iamwavecut/ninfer-all/issues/392) | 21 Nov 18:06 | open | GlasslessPizza: Inkling's throughput log shows no prefill rate while prefilling (`running 1 (prefill 1)` only), then dumps "prefill 19.8k tok/s (98,763 tok)" in one 5-s window. Decode after that ~99K prompt: **36.4–64.7 tok/s**. Maintainer (20:33): "this model is odd enough with the way it runs". The reporter's GPU is not stated in #392. In [#358](https://github.com/iamwavecut/ninfer-all/issues/358) the same user runs an **RTX 3090 on Windows**. **GUESS:** same card, i.e. 82 SMs → default full-visit splits = 20, like ours. Its ~99K decode drop is consistent with our splits finding. |
| [#384](https://github.com/iamwavecut/ninfer-all/issues/384) | 20 Nov 22:47 | open | Not Inkling (Qwen3.8-27B, TP2, V100, rk8v4): `gguf matrix product: unsupported geometry` on a ~100K prompt at `--max-context 200000`, engine-wide exit 2. Listed only as a long-context failure mode in the shared GGUF path. |

### 1.4 The NInfer lineage

The lineage comes from [CONTRIBUTORS.md](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/CONTRIBUTORS.md):
Neroued/ninfer → Don-Chad/ninfer-3090 → ashalliants/ninfer-3090 → iamwavecut/ninfer-all, with ports from about
15 forks.

| Repo | Last push | Inkling? |
|---|---|---|
| [Neroued/ninfer](https://github.com/Neroued/ninfer) (upstream, sm_120a/RTX 5090 native routes) | 18 Nov 17:14 | none (no issues or PRs match "inkling") |
| [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090) (parent of ninfer-all on GitHub) | 31 Oct | none |
| [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) | 21 Nov 20:47 | **own implementation**, table below |
| [wallawalla47/infernix](https://github.com/wallawalla47/infernix) | 21 Nov 17:51 | design doc only: [`ee21566d`](https://github.com/wallawalla47/infernix/commit/ee21566d10cb) (20 Nov 23:18), `docs/maintainer/inkling2_mini-design.md` (1,177 lines) |
| [MirkoCovizzi/ninfer-rtx5090-mobile](https://github.com/MirkoCovizzi/ninfer-rtx5090-mobile) ("RTX 5090 Mobile"; its adaptive MTP is ported into ninfer-all) | 4 Oct | none, stale |
| Forks of ninfer-all pushed since 20 Nov 12:00 | volkermauel (PR #393), Joncoreman (mirror of master), 13thblade/ninfer-all-QSA (Qwen QSA) | only #393 |

**ashalliants/ninfer-3090 Inkling PRs** (an independent FP32/BF16 "program" design on V100, not the GGUF executor
of ninfer-all; author's PRs are Claude Code sessions):

| PR | UTC (21 Nov) | What | Relevance to us |
|---|---|---|---|
| [#530](https://github.com/ashalliants/ninfer-3090/pull/530)–[#532](https://github.com/ashalliants/ninfer-3090/pull/532) | merged 05:38–06:01 | spec, NumPy reference, CPU llama.cpp golden; exact GGUF storage with `ggml_nvfp4`; text MVP | reference material |
| [#533](https://github.com/ashalliants/ninfer-3090/pull/533) | 06:09 | decode 20.5 → 60.9 tok/s on V100. nsys: about **2,100 small kernels/step**, "launch count matters only through each kernel's fixed latency"; a CUDA graph alone gave no speedup | decode-bottleneck evidence (other engine) |
| [#534](https://github.com/ashalliants/ninfer-3090/pull/534), [#536](https://github.com/ashalliants/ninfer-3090/pull/536) | 06:16, 06:31 | batch/fuse per-visit launches; loop controllers in two launches | same direction ninfer-all took before release |
| [#539](https://github.com/ashalliants/ninfer-3090/pull/539), [#542](https://github.com/ashalliants/ninfer-3090/pull/542) | 06:58, 12:56 | DSpark drafter; `--spec dspark` 1.28× greedy (V100) | drafting data |
| [#546](https://github.com/ashalliants/ninfer-3090/pull/546) | 18:57 | opt-in `--dense-q8 head\|all` (re-encode BF16 dense to Q8_0): `all` +9.7% serve, KLD 6.3e-3, argmax 96.2% | n/a (our attention weights are already GGUF) |
| [#547](https://github.com/ashalliants/ninfer-3090/pull/547)–[#549](https://github.com/ashalliants/ninfer-3090/pull/549) | 19:05–19:36 | bit-exact launch fusions (gate in attention, K/V append in head norms, FFN norm in routing, one q/k/v projection launch): 1,282 → 966 kernels/step, +5.3%, +0.9%, +1.4% | **design ideas for ninfer-all decode** (§5) |
| [#550](https://github.com/ashalliants/ninfer-3090/pull/550) | 19:44 | DSpark drafter reads compact (Q8) weights: +3.9% | n/a |
| [#551](https://github.com/ashalliants/ninfer-3090/pull/551) | 19:51 | **fix: DSpark drafter failed with HTTP 500 past 23,040 keys** (scores held in shared memory) → split-K online softmax | Their bug only. ninfer-all's drafter uses the shared online-softmax `attention_kernel` (`uniform`, 8 rows/block, `decode_splits_full`) with no key cap (code reading, executor.cpp ~line 1050). |
| [#553](https://github.com/ashalliants/ninfer-3090/pull/553) | 20:47 | **split decode attention** (blocks of 256 keys once a column sees >512 keys): 1.44× at 1K, 2.43× at 16K, 3.22× at 30.8K. **FP16 KV rings by default** (from FP32). Measured over 1.5e9 K/V values: max\|K\| 21.7, max\|V\| 11.3, <0.01% subnormal, mean relative rounding 1.76e-4 (BF16: 1.41e-3) | **same idea as our (c)**, with the split count scaling with context. Also evidence that F16 K/V storage is safe for this model. |
| [#554](https://github.com/ashalliants/ninfer-3090/pull/554) | open (18:38) | **tensor-core prefill** by default (FP16 MMA, FP32 accumulate; `--prefill-math fp32` opt-out), including one-pass flash attention over FP16 rings. Quality: KLD within the reorder noise floor at 2K/16K. V100: 2,096 / 1,968 tok/s at 2K/10K | **same idea as our (b)**. Tested only to 16K. **GUESS:** if its P goes to FP16 before the PV MMA, it has our (d) underflow at long context. Worth telling them. |
| [#555](https://github.com/ashalliants/ninfer-3090/pull/555) | open (19:48) | 256K with DSpark + vision on 32 GB V100; `--dspark-window auto`. Windowing the drafter at ~101.8K prompts kills acceptance on summarize (115/159 whole-context vs 12/27 windowed) | long-context drafting data |

---

## 2. Long-context problems, precision, memory (Q2)

- **No upstream report of wrong answers past a few hundred K tokens, of F16 precision trouble, or of
  Inkling memory limits.** Nothing exists in ninfer-all issues/PRs/docs or in ashalliants/Neroued/Don-Chad/infernix.
  Upstream's longest Inkling evidence: the bench to 10,000 tokens. Others: a 5,748-token document, perplexity in
  4,096-token windows, an FP64-reference check on 1,150 tokens. ashalliants goes to 30,840-token KLD (#553) and
  ~101.8K prompts (#555).
- **The released kernel keeps P in FP32** (`attention_kernel`, kernels.cu lines 768–925 at `395ce8b`: F16 K/V
  tiles of 16 keys in shared memory, scores/softmax/PV in FP32). So upstream cannot hit our (d). It exists only in
  tensor-core kernels that convert P to F16 (ours; possibly ashalliants #554, **GUESS**).
- **F16 K/V storage is numerically safe for this model** (ashalliants #553 statistics above; Q/K are L2-clipped
  and V RMS-normed, `kv_post_kernel`).
- **Context cap.** `inkling2_core.cpp` (~line 264) only *warns* if `--max-context` > `max_position_embeddings`.
  No rotation scaling is accepted (no RoPE in full layers). Log-position scaling of Q and r in full layers:
  `tau = 1 + alpha·log(max(1,(p+1)/floor))` (`query_post_kernel`, kernels.cu ~line 632).
- **Memory, from the docs.**
  - [`docs/inkling2.md` §Running](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/inkling2.md#running):
    F16 KV is 32 KiB/token plus 224 MiB of rings/histories. With `--expert-residency host` the GPU keeps 1.6 GiB
    of weights, two whole-layer banks of 1,337 MiB, and a cache "of as many experts as fit". The host pins
    13.1 GiB.
  - [`docs/gemma4.md` §Expert residency](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/gemma4.md#expert-residency),
    which `inkling2.md` points to for the shared transport: "Growing KV". The KV is backed as sequences grow (in
    256-position tiles), and the **expert cache gives slots back** when KV needs memory beside the 320 MiB graph
    reserve. Startup checks that the whole context fits beside the banks, and "the cache can shrink to no slots".
- **Consequence for our 1M unit.** **GUESS**, from arithmetic with the numbers above plus our 17 KiB/token:
  - At ~1M tokens, 8-bit KV (≈16.7 GiB) leaves the elastic cache only ~0.5–1 GiB of the 13.1 GiB of experts.
  - So long-context decode (our 19 tok/s at 968K) pays for **expert misses (copies plus the CPU share) on top
    of the KV stream**. KV alone is ≈15.7 GiB/token at 968K, ≈20 ms at ~800 GB/s, against 52 ms measured.
  - A 12.8 KiB (rk8v4-like) or ~9 KiB (4-bit) format would hand ~4–8 GiB back to the expert cache at 1M.
  - Check it with the throughput log's `host x% (time)` field and the startup "expert cache" line at 968K.

---

## 3. Drafting: DSpark, DSpine, n-gram (Q3)

- **ninfer-all after our base: no runtime drafting changes.** #390/#391 only add DSpark numbers per artifact, all
  greedy with experts on the GPU:
  - UD-IQ1_M / Q2_K_XL / Q3_K_XL on an RTX 3090: essay 124.3/121.3/113.5 plain, 128.9/130.3/126.1 with
    DSpark (1.67/1.92/2.03 a round).
  - UD-Q8_K_XL on an A6000: 67.3 → 72.9 (1.76).
- **Behaviour in the release we run** (unchanged). Without `--spec`, an artifact that carries the drafter uses
  DSpark while one request runs: 3 drafts adapting, `--draft-min-p 0.5`. Lookup (`--lookup-ngram`) and DSpine
  (`--spec dspine --draft-model`, none published for Inkling) also work. N-gram copy drafts and their archive are
  not built for Inkling.
- **Measurements in `docs/inkling2.md` (at our base already):**
  - **RTX 3090, temperature 1.0:** essay 108.8/115.4 (two seeds) vs 109.7 plain = **0.99×/1.05×**; Python
    136.5 vs 109.9 = 1.24×. Greedy: 1.14× essay, 1.41× Python, 1.26× document.
  - **Context lookup** (3090, greedy): essay 111.6 vs 109.7, Python 117.9 vs 109.9.
  - **RTX 50-series, greedy essay only:** RTX 5090 1.19× (179.4 → 213.3). RTX PRO 4500 Blackwell (82 SMs, the
    closest to our GB203 laptop) 1.07× (124.2 → 132.9); its Server Edition 1.06×.
  - **50-series with experts in host memory:** RTX 5080 1.11×, 5070 **0.98×**, 5060 Ti 1.03×, 5060 **0.97×**.
  - **No temperature-1.0 numbers on 50-series and none on laptop GPUs.** Host experts shrink DSpark's gain to
    0.97–1.11× (docs: "less than on the cards that keep them on the GPU").
- **Long context (GUESS from code).**
  - Verification rows run the `kRows = 1` decode path: grid `(t, kv_heads, splits)`, kernels.cu
    `attention()` ~line 1815. Each of the T rows streams the full-attention KV separately (unless L2 catches
    it), so at 500K+ a DSpark/lookup round costs roughly T times the attention of a plain step.
  - DSpark also keeps its own full-context F16 cache for its global layer.
  - ashalliants #555 shows drafter acceptance collapses if that layer is windowed.
  - Together this supports our "no DSpark" choice for the 1M unit. A short-context unit at temperature 1.0 would
    gain at most a few percent with host experts.

---

## 4. How to upstream: the contribution rules, concretely (Q4)

Sources: [CONTRIBUTING.md](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/CONTRIBUTING.md) (last
touched 21 Nov `2edd467f`), [AGENTS.md](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/AGENTS.md),
[PR template](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/.github/pull_request_template.md),
[op-development.md](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/maintainer/op-development.md).

1. **Issue first, always.** Every bug, performance opportunity or feature starts as an Issue. Wait for the
   maintainer to confirm scope and direction. "A pull request without a linked, confirmed Issue may be closed
   without detailed review." The maintainer may take the idea and implement it himself.
2. **One PR = one engineering decision**, targeting `master`. It brings its implementation, tests, tooling and
   active docs together. No unrelated cleanup and no bundling. Draft PRs are welcome for measurement once the
   direction is agreed.
3. **Ported work keeps its author** and names the source repo and commit, and says whether it is a clean
   cherry-pick or adapted. If the same change is still under review upstream, let it settle there first.
4. **Lossless by default.**
   - Floating-point changes must stay within each Op's oracle criterion.
   - Lower precision than the current default (storage, accumulation, exchanged partials) is **lossy**. It
     needs maintainer agreement in the Issue, ships **off by default** as an option, and reports quality
     (perplexity, task accuracy) next to speed. `--kv-dtype` formats are explicitly options of this kind.
   - For any change, time a ≥5K prompt as well as short ones, and compare greedy ids and logprobs on long
     prompts against master.
5. **Every family** (a shared mechanism covers Qwen3.5-core, Flash-Next, Gemma 4, Flint, DeepSeek-V4.1 and
   Inkling 2). A new family is expected to bring the shared features, **including "the `--kv-dtype` formats it
   can store"**, so quantized Inkling KV is in scope by the rules.
6. **Every platform.**
   - The change must build and run on sm_70, 75, 80, 86, 89 and 120a; CUDA 12.x and 13.x (120a: ≥13.1, not
     13.2.0/13.2.1); Linux GCC and Windows MSVC.
   - Kernels that need newer instructions are gated, and the other targets keep a working route. Our
     `mma.m16n8k16` F16 path needs sm_80+ gating, with the scalar kernel kept for sm_70/75.
   - **Tuning constants come from measured device profiles.** A constant from another card is a hypothesis.
     Memory defaults follow free memory and are checked on the smallest affected card.
7. **Best default:** a lossless change that wins everywhere becomes the default. A mixed one selects itself from
   measured conditions (profile, request shape, free memory) or stays behind an option.
8. **Comparable measurements.**
   - Cover every affected family, card class and KV format, one point each at least.
   - Report the worst case and every regression.
   - A/B on the same host and build, same token ids, **a unique nonce per prompt** (defeats the prefix cache),
     interleaved, idle host.
   - Comparisons with other engines use their latest release and fastest documented flags.
9. **Docs describe the current state.**
   - No dated logs or "what we tried". Measurements go in as reference tables with conditions. Credits go to
     CONTRIBUTORS.md.
   - A user-visible change updates the family guide, `docs/cli.md`, `docs/serving.md` and `--help` in the same
     PR.
   - README "What's New" takes novelties only (no fixes): one line per date, a few words and a link.
10. **Tests and tooling.**
    - A new kernel gets an independent FP32/FP64 oracle test at real shapes and route boundaries, for every
      schedule, plus one `compute-sanitizer` racecheck and synccheck run.
    - Tests follow `tests/README.md`, and tests that need artifacts skip when the artifact is absent.
    - **Product modes are CLI/serve options or device-profile entries. Environment variables are only for
      diagnosis/A-B** (our `NINFER_INKLING_KV_Q8/Q4` and `NINFER_INKLING_DECODE_SPLITS` must become options or
      profile keys).
    - Commit subjects follow **Conventional Commits, lowercase type**: `feat`, `fix`, `perf`, `bench`, `test`,
      `build`, `refactor`, `docs`, `chore`. The maintainer's style is `feat(inkling2): …` / `perf(attention): …`
      as plain sentences.
11. **Op qualification** (op-development §6): an independent naive oracle over decoded inputs, suite-owned named
    criteria (no per-case tolerance overrides), and normwise bounds with a gross pointwise cap for attention.
    Performance claims need an Op benchmark for an Op claim and a whole request for an end-to-end claim.
12. **PR description** (template): Problem and scope (linked Issue), Implementation, Coverage (families, targets,
    platforms, **KV formats**, exclusions with reasons, lossless or opt-in lossy, default changes), and
    Verification (commands, results, what was *not* run).
13. **Review policy.** Review is not guaranteed. PRs get closed without review if they were unconfirmed, out of
    scope, bundled, lacking evidence, unexplainable by the contributor, or would need maintainer redesign.
    AGENTS.md adds: AI-assisted work is fine but the contributor owns it, and "selective reporting and evidence
    gaming are prohibited". Report regressions and gaps in the reply itself.

Precedent useful for our (b)/(d): the Qwen families already have a **lossy, opt-in fast prompt-attention kernel
with FP16 PV accumulation per 64-key tile**, behind `--fast-prefill-kernel` plus the device-profile key
`attn_prompt_fast` ([serving.md](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/serving.md) flag
table). An Inkling TC far-key prompt kernel fits that contract.

---

## 5. Decode bottlenecks for Inkling (Q5)

**What upstream documents** ([inkling2.md §What runs/§Measurements](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/inkling2.md#measurements),
[performance.md §Inkling 2 Mini](https://github.com/iamwavecut/ninfer-all/blob/8c6eed17e44e/docs/performance.md#inkling-2-mini)):

- **Decode is captured per batch width as CUDA graphs.** `run_graph`: the first run is eager, the second
  captures, later runs replay. executor.cpp line 2549 at base. 320 MiB graph reserve.
- **Vector kernels handle ≤8 tokens.** Decode/verify calls of ≤16 rows spread each depth mix and residual update
  over one-warp blocks. Controllers run as 9 products in 2 launches, and the route kernel groups pairs by
  expert. These took the 3090 from **88.9 to 111.4 tok/s**. Only kernel-count/latency work moved decode.
- **Decode-128 by card** (experts on GPU, 21 Nov):

  | Card | Decode 128 | After 10K |
  |---|---:|---:|
  | RTX 5090 (575 W) | 182.1 | 163.6 |
  | PRO 6000 WS | 178.4 | — |
  | RTX 4090 | 140.1 | — |
  | **RTX PRO 4500 Blackwell (82 SMs, 200 W)** | **125.5** | 112.1 |
  | its Server Edition (165 W) | 112.4 | 100.6 |
  | RTX 3090 | 112.0 | — |

  The plain essay on the PRO 4500 is 124.2.
- **Host experts cost about 8.6% at 100% hits** (3090: 100.3 vs 109.7). Without the routing profile the cache
  only reaches 95% hits (86–88 tok/s).
- **No published kernel count per token for ninfer-all Inkling.** Its kernels use plain `<<<>>>` launches (about
  40 sites in kernels.cu) and **no PDL**. op-development says PDL is compiled out unless a 120a build sets
  `NINFER_PDL=ON`, and attention "measured no faster as a dependent".

**From the other implementations** (different engines, same model):

- ashalliants [#533](https://github.com/ashalliants/ninfer-3090/pull/533) and
  [#547](https://github.com/ashalliants/ninfer-3090/pull/547)–[#549](https://github.com/ashalliants/ninfer-3090/pull/549):
  2,100 → 1,282 → 966 kernels per decode step. Small kernels cost "a fixed few microseconds whatever they do".
  "Fusion is the remaining lever". Each bit-exact fusion round gave 1–8%.
- Infernix design §4 ([link](https://github.com/wallawalla47/infernix/blob/ee21566d10cb/docs/maintainer/inkling2_mini-design.md)),
  with RTX 5090 constants: an empty graph-replayed kernel costs 2.82 µs, and a weight-streaming kernel ≈1.4 µs
  plus bytes/1.67 TB/s. Model: `t = bytes/1.67 TB/s + 48 × f`, with f = 29–52 µs non-streaming time per visit
  at T = 1, which is **1.4–2.5 ms/token of pure latency**. Its long-context model: full KV adds 8×2.06 KiB/token
  (INT8) → ~165 tok/s at 128K. TokenSpeed's decode uses a fixed 32 splits at the served context for full layers
  (per that doc).

**Where our laptop's decode goes (GUESS, reasoned from the above):**

1. **Hardware explains most of 182 vs 112–122.**
   - Our GB203 (82 SMs, 896 GB/s, 175 W) is the same die class as the RTX PRO 4500 Blackwell (82 SMs in
     upstream's device profile, 125.5 @ 200 W and 112.4 @ 165 W).
   - The desktop 5090 has 170 SMs and about 2× the bandwidth. Since 182/125 ≈ 1.46 rather than 2, decode is
     partly latency-bound (≈1,000 launches/token × ~2–3 µs; **GUESS**: ~20 kernels per visit × 48 visits from
     reading `visit()`/`experts()`).
   - **Our 112–122 tok/s with host experts is already at the expected level for this die and power.** No
     upstream setting is missing.
2. **Host experts:** up to −8.6% (3090 data). Testable on our card at short context with
   `--expert-residency device` (UD-Q4_K_XL plus small KV fits in 24 GB).
3. **Decode attention kernel** (scalar, 16-key tiles). For decode, a block is 4 warps but only `group = 3` query
   heads are active, so **25% of the warps idle** in the score/PV loop (`row_ok` in `attention_kernel`).
   **GUESS** that this matters only at long context.
4. **No device profile for the RTX 5090 Laptop.** `docs/gpus.md`: "laptop GPUs are not listed". Profiles match on
   name + SM count, so it calibrates once at first start (35–75 s) and stores to the profile file. Check that
   ours did, and that the stored entry's `route_catalog` digest still matches after the rebuild (stale entries
   are ignored and recalibrated).
5. **Long context.** The default `decode_splits_full = clamp(2·SMs/kv_heads, 1, 128)` gives 20 on 82 SMs. The
   combine kernel caps splits at **128** (`kCombineThreads = kD`, line 930; `attention()` throws above 128), so
   our 128 is the ceiling. Beyond that, a wider combine or a two-level combine would be needed. At ~1M tokens the
   expert-cache squeeze (§2) is probably the larger loss.

---

## 6. Recommendations

**Pull in (rebase our patches from `395ce8b` onto master `8c6eed17`):**
- **Optional.** The post-release commits are new formats, artifacts and a TP fix. They bring no speed or
  long-context change for UD-Q4_K_XL. Rebase when convenient. Expect conflicts in `executor.cpp`
  (#391 BF16 paths), `kernels.cu/.h` (new `bf16_expert_rows`) and `model.cpp` (vision dense loader).
- **Watch PR #393.** If it merges, switch our KV patch to its `--kv-dtype rk8v4|rk4v4` planes and port our TC
  prompt kernel and P fix to read them. Until then keep ours.

**Upstream (in this order, each one an Issue first):**
1. **Comment on PR #393** (no competing PR). Offer our long-context evidence: 8-bit NLL-free at 196K windows,
   4-bit+WHT +0.09% there, exact retrieval at 968K, and decoys and two-step tests at 200K and 500K. Offer the
   Hadamard rotation as data for rotating its 4-bit keys/values. This is the cheapest high-value contribution.
2. **Issue: Inkling decode splits are too few at long context** (20 on 82-SM cards; ours +34% at 124K with
   128; #392's ~99K decode drop on an RTX 3090 is consistent).
   - Propose a split count that scales with keys (as ashalliants #553 does: ~256–1,024 keys per split, capped
     at 128), chosen automatically. That makes it lossless within the oracle (sum order only) and a default
     candidate.
   - It needs measurements on several card classes, which we cannot supply. Say so.
3. **Issue: O(L²) scalar prompt attention** (~251 tok/s average at 387K).
   - Propose our sm_80+ `mma.m16n8k16` far-key path as an **opt-in lossy route** under
     `--fast-prefill-kernel` / `attn_prompt_fast`, with the scalar kernel kept for sm_70/75 and as default
     until measured.
   - Include our F16-underflow-of-P fix as part of that kernel's correctness story.
   - Bring an Op benchmark, an FP64-oracle test, compute-sanitizer runs, and KLD/NLL plus long-context
     retrieval.
4. **Field/performance report.** Write up an RTX 5090 Laptop (GB203) Inkling run at 1M context with host
   experts (our numbers). It is the only public >100K Inkling data, and upstream has no laptop rows.
5. Rules to meet: no env-var modes; Conventional Commits; docs in the current-state style; MSVC-safe code (#387
   shows the maintainer fixes MSVC breakage, so avoid generic-lambda/constexpr tricks); list unrun targets.
6. **Cross-fork note to ashalliants #554:** check FP16 P underflow at ≥256K (their TC flash attention was tested
   to 16K).

**Changes to our setup worth testing (all GUESS until measured):**
- **1M unit:** at ~1M, 8-bit KV (≈16.7 GiB) starves the elastic expert cache. Measure the miss/host share at
  968K, then try a smaller KV.
  - Our 4-bit+WHT costs +0.09% NLL at 196K.
  - An int8-K/int4-V hybrid like #393's rk8v4 is 12.8 KiB/token.
  - Either returns 4–8 GiB of experts to the GPU and should raise the 19 tok/s at 968K.
- **Short-context speed:** run once with `--expert-residency device` at short context to size the host-expert
  penalty. Confirm the laptop's calibrated device profile is current after each rebuild.
- **Keep DSpark off for the 1M unit.** Host experts give ≤1.11× even greedy on 50-series; temperature 1.0 is
  about 1.0×; long-context verification multiplies attention reads.
- If we ever take a newer Hub artifact with a Q8_0 tower, the binary must be ≥ `2026-11-21.3`.

---

## Sources (all accessed 21 Nov 2026, 20:30–21:24 UTC)

- Repo, tags, release: https://github.com/iamwavecut/ninfer-all · https://github.com/iamwavecut/ninfer-all/releases/tag/2026-11-21.4 · tags `2026-11-21.2` (`395ce8b8`), `.3` (`7fcbbb13`), `.4` (`bd8195f4`)
- PRs: [#385](https://github.com/iamwavecut/ninfer-all/pull/385) [#386](https://github.com/iamwavecut/ninfer-all/pull/386) [#387](https://github.com/iamwavecut/ninfer-all/pull/387) [#388](https://github.com/iamwavecut/ninfer-all/pull/388) (in our base) · [#389](https://github.com/iamwavecut/ninfer-all/pull/389) [#390](https://github.com/iamwavecut/ninfer-all/pull/390) [#391](https://github.com/iamwavecut/ninfer-all/pull/391) (after) · [#393](https://github.com/iamwavecut/ninfer-all/pull/393) (open)
- Issues: [#383](https://github.com/iamwavecut/ninfer-all/issues/383) [#384](https://github.com/iamwavecut/ninfer-all/issues/384) [#392](https://github.com/iamwavecut/ninfer-all/issues/392) [#358](https://github.com/iamwavecut/ninfer-all/issues/358)
- Code at base `395ce8b8`: `src/models/inkling2/kernels.cu` (attention 709–925, `kCombineThreads` 930, dispatch 1690), `src/models/inkling2/executor.cpp` (splits 431, graph reserve 1204, `run_graph` 2549), `src/runtime/engine/inkling2_core.cpp` (KV gate ~145, context warning ~264)
- Docs at `8c6eed17`: `docs/inkling2.md`, `docs/performance.md` §Inkling 2 Mini, `docs/gemma4.md` §Expert residency, `docs/device-profiles.md`, `docs/gpus.md`, `docs/cli.md` (KV formats), `docs/serving.md` (`--fast-prefill-kernel`), `docs/maintainer/op-development.md`, `CONTRIBUTING.md`, `AGENTS.md`, `CONTRIBUTORS.md`, `.github/pull_request_template.md`
- ashalliants: PRs [#530](https://github.com/ashalliants/ninfer-3090/pull/530)–[#555](https://github.com/ashalliants/ninfer-3090/pull/555) (Inkling subset listed in §1.4)
- Infernix design: https://github.com/wallawalla47/infernix/blob/ee21566d10cb/docs/maintainer/inkling2_mini-design.md
