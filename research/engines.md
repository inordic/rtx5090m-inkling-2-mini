# Inkling 2 Mini: inference engines and fastest path on one RTX 5090 Laptop GPU (24 GB, sm_120)

Research snapshot: **20 Nov 2026, about 22:35 UTC** (release day). Everything below comes from primary sources (GitHub PRs and releases, HF repos, vendor docs and recipes) unless it is marked **GUESS** or **ESTIMATE**. Things change hourly today, so re-check PR states and release manifests before acting.

Nothing was posted anywhere. No weights or binaries were downloaded. The only exception: GGUF *headers* (metadata and tensor-type table, no tensor data) were range-read from three files to check the layout, then deleted.

---

## 0. TL;DR for a 24 GB mobile GB203

1. **Today, only llama.cpp fits 24 GB with usable context.** vLLM and SGLang load the native 19.5 GB checkpoint plus the 0.64 GB MTP head. SGLang's verified RTX 5090 (32 GB) recipe already caps context at 64K (32K with DSpark), so 8 GB less leaves almost no KV pool (ESTIMATE).
2. **Use Unsloth's fork with `UD-Q4_K_XL` (17.63 GB) plus the DSpark Q8_0 drafter (0.40 GB).** The GGUF header shows that UD-Q4_K_XL keeps the **original NVFP4 experts** of layers 0–19 (with per-expert F32 `.scale`). Only the MXFP8 experts of layers 20–23 and the attention, embedding and output weights become Q8_0. In effect it is the native checkpoint. llama.cpp builds sm_120 as `120a`, so the Blackwell FP4 MMA path is compiled in.
3. **Memory trap: dense relative-bias compute buffer.** The current Unsloth prebuilts (b12568, b12572) and upstream master build a dense F32 relative-position bias over the whole cache × ubatch × heads, about 99 KiB per context token at `-ub 512`. Measured on the looped Q4_K_XL with `-np 4 -kvu -ub 512 -fa on`: 25.5 GB compute buffer at 262K; 64K projection 6.5 GB with `-fa on`. Unsloth PRs **#385 (chunking) and #386 (banded FA)** cut this to 2.5 GB at 262K and 0.79 GB at 64K. They are pinned in the fork's `pr-set.json` (since 20:41 UTC) but **not** in the b12568/b12572 prebuilt manifests. Wait for the next prebuilt and check its manifest, or build the mix yourself (§2.6).
4. **DSpark in llama.cpp:** `--spec-type draft-dspark --spec-draft-n-max 3` (llama.cpp's default n_max is 3; it is clamped to 7). Unsloth measured 643/1120 drafted tokens accepted (57%, greedy, 4 prompts × 256 tokens). Datacenter engines report a mean acceptance length of 3.5–4.1 with 7–8 draft tokens.
5. **Two incompatible GGUF layouts exist.** Unsloth uses `inkling2` with `block_count=48` and `loop.core_*`, and needs the Unsloth prebuilt ≥ b12568. ggml-org/upstream uses `inkling2_loop` with `block_count=24` and `loop.start/end/count`, and needs upstream master ≥ 29b52d39, which is not in any tag yet. Each fails in the other's build.

---

## 1. Unsloth guide — https://unsloth.ai/docs/models/inkling-2-mini (page "Last updated" 2026-11-20 ~22:00 UTC)

- Headline: "26.4B MoE (5.4B active)", "Run on 16GB RAM or 24GB RAM for full precision".
- "Use an Unsloth or llama.cpp build with looped-layer support and per-expert NVFP4 scales."
- "Inkling 2 support is not in upstream llama.cpp yet, so use our `b12568-mix-8eebad4` build". That was true when written; upstream merged #32694 at 22:01 UTC, but it only handles the ggml-org layout (see §2).
- **Recommended sampling (table):** Temperature `1.0`, Top-p `1.0`, Top-k `0`, Min-p `0.0`. The GGUF metadata carries the same values: `general.sampling.temp=1.0`, `top_k=0`, `top_p=1.0`, `min_p=0.0`.
- Context: "The model card uses 32K context and the embedded chat template in its llama.cpp example. Reduce context length if memory is limited."
- **Memory table (RAM+VRAM or unified):** 1-bit 9 GB · 2-bit 10–11 GB · 3-bit 13–15 GB · 4-bit 17–18 GB · 8-bit 24 GB. "UD-Q8_K_XL is full precision. The recommended quant is UD-Q4_K_XL (17.6 GB)." `mmproj-F16.gguf` adds 639 MB.
- **Quant KLD vs UD-Q8_K_XL (7 domains, identical llama.cpp settings).** The reference keeps the original NVFP4 experts and stores the other weights in BF16.

| Quant | GB | mean KLD | same top token |
|---|---|---|---|
| UD-IQ1_S | 7.76 | 0.0911 | 89.4% |
| UD-IQ1_M | 8.02 | 0.0867 | 90.2% |
| UD-IQ2_XXS | 8.49 | 0.0726 | 90.6% |
| UD-Q2_K_XL | 9.14 | 0.0595 | 91.6% |
| UD-IQ3_XXS | 11.66 | 0.0269 | 94.7% |
| UD-Q3_K_XL | 13.63 | 0.0174 | 96.3% |
| UD-IQ4_XS | 15.73 | 0.0109 | 97.7% |
| UD-Q4_K_M | 16.61 | 0.0108 | 97.9% |
| UD-Q4_K_XL | 17.63 | 0.0107 | 98.0% |
| UD-Q8_K_XL | 22.87 | reference | |

- **Exact commands on the page:**
```bash
# Unsloth Desktop/CLI
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth run --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0

# llama.cpp prebuilt (Linux CUDA; page says swap cuda12-portable -> cuda13-portable for CUDA 13)
curl -L -o llama.tar.gz https://github.com/unslothai/llama.cpp/releases/download/b12568-mix-8eebad4/app-b12568-mix-8eebad4-linux-x64-cuda12-portable.tar.gz
mkdir -p llama.cpp
tar -xzf llama.tar.gz -C llama.cpp
./llama.cpp/llama-server --version

hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-F16.gguf --local-dir Inkling-2-Mini-GGUF

./llama.cpp/llama-server \
    --model Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --mmproj Inkling-2-Mini-GGUF/mmproj-F16.gguf \
    --jinja --ctx-size 32768 --n-gpu-layers 99 --parallel 1 \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --host 127.0.0.1 --port 8080
```
  - "For text-only chat, omit the projector … and drop `--mmproj`. If memory is limited, reduce `--ctx-size` or `--n-gpu-layers`. For CPU-only … `--n-gpu-layers 0`."
- **The docs page has no DSpark flags, reasoning-effort settings, tool-calling notes, speed numbers or known-issues section.** DSpark usage is only in the HF repo's `dspark/README.md` (§3).
- HF discussion #2 (danielhanchen, 20 Nov 21:16 UTC): "The context length estimate is bigger than Unsloth expects it to be - you will need to set it manually". This concerns Unsloth Desktop's auto-fit.

## 2. llama.cpp: which build carries what

### 2.1 Unsloth fork prebuilts (github.com/unslothai/llama.cpp/releases)
- Pipeline: an "aged" upstream `b####` tag plus the pins in `scripts/unsloth/pr-set.json`, merged by CI.
- The git tags `b12568-mix-8eebad4` and `b12572-mix-8eebad4` both point at fork-master commit `d20fe006` (tooling only). The merged tree ships as the release asset `llama.cpp-source-<tag>.tar.gz`. For b12572 the mix commit is `a5ba2dd`, which is not on GitHub.
- **b12568-mix-8eebad4** (published 2026-11-20 21:12 UTC; base b12568) and **b12572-mix-8eebad4** (21:54 UTC; base b12572). Inkling pins, from `llama-prebuilt-manifest.json`:
  - unslothai#378 `e65c374` Inkling 1 (ggml-org#25731) on b12533. Carries `GGML_OP_FLASH_ATTN_EXT_BANDED` and the CUDA banded kernels.
  - ggml-org#32218 `78d7794` "feat: Inkling 2 DSpark support" (pwilkin).
  - unslothai#389 `6196d98` "repeating fixes": looped layers with GGUF keys `%s.loop.core_start`, `%s.loop.core_end` and `%s.num_loops` (pass count). One block per layer visit, each visit with its own KV, weights shared per physical layer. `is_varloop` is **not** supported.
  - unslothai#390 `8aa2f23` "MTP fixes": DSpark taps count layer visits. `llama-quantize` keeps DSpark fuse weights F32 (F16 asserted soft_max on CUDA). "BF16 and Q8_0 drafts give the same acceptance".
  - **Not included:** unslothai#385 `8825dc2` and #386 `523e465`. The manifests' `merged_prs` lack them, although `pr-set.json` on master has listed them since #392 (20:41 UTC).
- Linux CUDA assets per tag, from `.github/workflows/unsloth-prebuilt.yml`:
  - `cuda13-newer`: CUDA 13.3, archs `86 89 90 100 120`, 304 MB tar.gz.
  - `cuda13-portable`: `75 80 86 89 90 100 120`, 418 MB.
  - `cuda13-older`: `75 80 86 89`.
  - Matching cuda12 variants use CUDA 12.8.
- llama.cpp's `ggml-cuda/CMakeLists.txt` rewrites plain `12X` to `12Xa` ("Blackwell FP4 tensor core instructions are not forwards compatible"). Upstream `mma.cuh` has a native `mma.sync…kind::mxf4nvf4…e2m1` (NVFP4) path.
- **GUESS:** the 13.3-built binaries should run on driver 595.58 (CUDA 13.2) through CUDA minor-version compatibility, since they ship sm_120a SASS and need no JIT. If you see "driver version is insufficient", build from source with the local 13.2 toolkit.

### 2.2 Upstream ggml-org/llama.cpp status (20 Nov, ~22:30 UTC)
- **#32694 "Inkling 2 Mini"** (pcuenca): **MERGED 2026-11-20 22:01 UTC**, merge commit `29b52d398b29`. Reviewed offline by ngxson and CISC.
  - Adds arch `inkling2_loop` (`src/models/inkling2-loop.cpp`) with keys `{arch}.loop.start/.end/.count/.gate_rank/.varying`.
  - Adds loop tensors `blk.N.loop_msg_query`, `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`.
  - Uses per-pass cache slots (`n_layer_all = 24 + 2*12 = 48`), each slot with its own KV and conv state.
  - Supports variable loops (`varying`).
  - Throws if `n_layer_nextn` > 0, so there is no in-model MTP.
  - **Not in any release tag yet:** the latest tag is b12590 at 19:02 UTC. Build master yourself.
- **#32217** "add Inkling 2 support (text + vision)": merged 14 Nov (non-looped Inkling 2 Small).
- Related merged PRs:
  - #32381 inkling chat parser (16 Nov)
  - #32366 jinja `tojson(sort_keys=true)` (19 Nov)
  - #32294 image begin/end token placement (15 Nov)
  - #32430 mmproj conversion fix (16 Nov)
  - #32429 attention-mask fixes (19 Nov)
  - #32657 `ffn_gate_up_exps` scales (20 Nov 12:11 UTC, in b12577)
- **Open:**
  - #32218 Inkling 2 DSpark (pwilkin): open, `REVIEW_REQUIRED`, `mergeable=CONFLICTING`. So upstream master has **no Inkling DSpark** yet. The generic `--spec-type draft-dspark` exists since #32016 (14 Nov).
  - #32695 "model: Inkling-2-Mini - looped arch" (danielhanchen, draft; the Unsloth layout).
  - #32268 Inkling-2 follow-ups (draft, includes vision fixes: "Embedding norm applied to token embeddings only, not to image embeddings (image captions were wrong)" and "mtmd: reproduce the reference bf16 patch preprocessing (image embeddings were 2.9% rel L2 off)"). Unclear whether these landed separately; GUESS: vision on upstream/Unsloth may be slightly off.
  - #32669 auto-apply `.scale` tensors.
  - #25731 Inkling 1 (draft).
  - #32187 (Inkling 2 stacked, draft; dropped from Unsloth's set).
- Upstream does **not** have the banded op (#378), the chunking (#385) or the banded FA (#386). Per #392: "Upstream has neither the banded op nor the chunking." So upstream master has the dense relative-bias memory blow-up at long context.

### 2.3 GGUF layout incompatibility (verified from headers and the HF discussion)
- **Unsloth root GGUFs** (`Inkling-2-Mini-UD-*.gguf`):
  - `general.architecture=inkling2`, `inkling2.block_count=48`, but tensors exist only for `blk.0–23` (734 tensors).
  - Keys `inkling2.num_loops=3`, `inkling2.loop.core_start=6`, `loop.core_end=18`, `loop.gate_rank=64`.
  - Loop tensors are `blk.N.loop_{attn,k,v,mlp}_{down,gain,forget}` plus global `loop_res_query`/`loop_kv_res_query`.
  - **Loads only in the Unsloth prebuilt ≥ b12568.**
  - Failure modes reported in HF discussion #6, 20 Nov 21:22–21:44 UTC: older or upstream builds give `check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`; plain older upstream gives `unknown model architecture: 'inkling2'` (discussion #2). "llama.cpp b12568-mix-8eebad4 can load the model" (uberchuckie).
- **`Shard_Rewrite/*.gguf_file`** (Unsloth, added 21:01–22:18 UTC): "the same tensors … byte for byte, in the `inkling2_loop` layout of ggml-org/llama.cpp#32694 … Stock #32694 needs one fix first: re-share the loop pass slots after the per-expert scale pass. Without it the later loop passes lose their per-expert scales and the output is wrong. These files are not for general use yet."
- **ggml-org/Inkling-2-Mini-GGUF** (created 20 Nov 13:33 UTC):
  - `inkling2_loop`, `block_count=24`, `loop.start=6 end=18 count=3 gate_rank=64 varying=False`, 704 tensors.
  - **No `.scale` tensors.** Experts are re-quantized (IQ4_NL) or Q8_0, so the per-expert-scale bug above does not apply. That is my inference from the header.
  - Files: `IQ4_NL` 17.63 GB (experts of layers 0–19 IQ4_NL, everything else Q8_0, imatrix), `Q8_0` 27.8 GB, `BF16` 52.2 GB, mmproj BF16 642 MB / Q8_0 346 MB.
  - KLD vs BF16 (wikitext-2, 40×512): Q8_0 0.0030 (97.6%), IQ4_NL 0.0095 (95.5%).
  - Header sampling: `temp=1.0, top_k=50, top_p=1.0, min_p=0.0`. That top_k=50 differs from Unsloth's top_k=0.
  - Card command: `llama serve -hf ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`. Variable loop: `llama serve -hf ggml-org/TML-d24-varloop-research-GGUF:IQ4_NL`.
- Comparison for the 24 GB laptop: UD-Q4_K_XL (native NVFP4 experts) and ggml-org IQ4_NL (experts requantized to IQ4_NL) are the same size, 17.6 GB. **GUESS:** UD-Q4_K_XL is the more faithful of the two, and it gets DSpark.

### 2.4 Known llama.cpp bugs and limits (Inkling 2 Mini)
- **Dense relative-bias compute buffer.** Sources: unslothai #385, #386, #392 and HF discussion #2.
  - "Inkling 2 builds a dense relative-position bias of `n_kv x n_ubatch x n_head` elements for every attention layer". For Inkling-2-Small it overflows 2^32 elements around 175K context at `-ub 512` (`GGML_ASSERT(s2 <= UINT32_MAX)`).
  - #392 measurements on the looped Q4_K_XL, `llama-server -np 4 -kvu -ub 512 -fa on`: compute buffer **25,531 MiB at 262,144 ctx** (2,509 with the pins); **101,563 MiB at 1M, load fails** (9,421 with the pins).
  - 64K projection: 9,659 → 5,147 MiB with `-fa off`; **6,513 → 787 MiB with `-fa on`**.
  - Quality with the pins: looped Q4_K_XL `-c 65536` banded KLD 0.0021 (98.1% top-1), "within batch-layout noise".
  - User reports on the current prebuilt:
    - Quidow, 2× RTX 3090, UD-Q8_K_XL, b12568: `-c 262144` q8_0 KV FA on → compute buffer about 26 GiB at `-ub 512`, about 6.9 GiB per card at `-ub 128`.
    - Windsage, single desktop RTX 5090 32 GB, Q4_K_XL, 132K ctx, q8 cache: auto-fit offloaded the experts of 47 layers to CPU (1.8 GiB GPU / 15 GiB CPU), "will run but it's not usable".
- **#386 banded path conditions:**
  - Requires flash attention on and a position-contiguous cache, so effectively **one sequence**: use `--parallel 1`. The dense fallback is used for "other cache layouts, **quantized or scaled K/V**, head sizes other than 64/128, devices that do not support the op, and ubatches of up to 32 tokens".
  - So `-ctk/-ctv q8_0` forces the (chunked) dense path. Quidow asked "Any chance the banded path will support q8_0 KV?"; no answer yet.
  - Small ubatches (decode, DSpark verify) stay dense "so the graph can be reused".
- **Multi-GPU layer split skew** (Quidow): `--split-mode layer` splits over 48 visits but weights exist for 24 layers, which put 20 GiB on GPU0. Workaround `--tensor-split 1,3`. Not relevant on one GPU.
- `--n-gpu-layers`/expert-offload counts are per layer **visit**: the log shows "All 49 layers are on the GPU. The expert weights of 47 layers are on the CPU".
- Decode speed hint (Quidow, UD-Q8_K_XL, 2× 3090, layer split, `-ub 128`): "Decode is ~25 t/s on a short prompt, which feels slow for 3.4B active". The user suspects the dense bias over the full cache; unconfirmed.
- Load log line seen on failing builds: `W load: special_eos_id is not in special_eog_ids - the tokenizer config may be incorrect`. Check the EOG list in the startup log; the correct stop is `<|content_model_end_sampling|>` (id 200006), see §6.
- Inkling 1 history (ggml-org#25731): int64 indexing for large MoEs, a banded FA kernel, "Non-CUDA GPU backends run the banded op on the CPU" (#32187).

### 2.5 DSpark in llama.cpp (HF `unsloth/Inkling-2-Mini-GGUF/dspark/README.md`, 20 Nov)
- Files:
  - `dspark-Inkling-2-Mini-Q8_0.gguf`: repo root, 0.40 GB, default, "accepts drafts at the same rate as BF16".
  - `dspark/dspark-Inkling-2-Mini-BF16.gguf`: 0.65 GB.
  - Both have 54 tensors, `general.architecture = dflash`.
- Drafter header (verified): `dflash.block_count=3`, `block_size=8`, `target_layers=[5, 23, 41, 48]` (layer visits), `markov_rank=256`, `sample_from_anchor=False`, `has_confidence_head=False`, `sliding_window=1024`, SWA pattern `[T,F,T]`, `final_logit_softcapping=30`. It borrows the target's token_embd and output head.
- Commands (verbatim):
```bash
llama-server -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL \
  --spec-type draft-dspark \
  --spec-draft-n-max 3

llama-server \
  -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -md dspark/dspark-Inkling-2-Mini-BF16.gguf \
  --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99
```
- Notes from the README:
  - "`--spec-draft-n-max` is clamped to 7: the trained block size is 8 … the first slot of each block is the last accepted token."
  - "Do not pin the drafter to one device (`-devd`)".
  - "`--mtp` / `--spec-type draft-mtp` do not apply".
  - "`--spec-draft-n-max 3` is llama.cpp's default and what Unsloth Studio uses. Values up to 7 are accepted".
  - "greedy output with the drafter is not guaranteed to be bit identical … the target's batched verification can flip near-tie tokens on CUDA."
- Upstream `common/speculative.cpp`: DSpark throws "DSpark draft has no confidence head: please set --spec-draft-p-min 0" if `p_min > 0`. The default `p_min` is 0.0, so **do not set `--spec-draft-p-min`**.
- Other relevant flags in upstream `common/arg.cpp`: `--spec-draft-sampling {greedy,probabilistic}` (default greedy), `--spec-draft-type-k/-v`, `-ngld`, `--spec-draft-n-ubatch`, `-hfd`. **GUESS:** with temp 1.0, `--spec-draft-sampling probabilistic` (what vLLM uses) may accept more. Test it.
- Acceptance measured by Unsloth (#392, looped Q4_K_XL): "DSpark draft (`--spec-type draft-dspark`), 4 greedy prompts x 256 tokens: output text identical, **643/1120 drafted tokens accepted**". Target compute buffers are unchanged with the draft.

### 2.6 Building the mix yourself (to get #385/#386 now)
- The Unsloth pipeline merges upstream tag + pins in `pr-set.json` order: 24423 → 378 → 32218 → 389 → 390 → **385 → 386** → 70 → 61 ….
- Plain `git merge` may stop on add/add conflicts. Their `scripts/unsloth/additive_merge.py` "Resolve[s] merge conflicts that are provably pure add/add, and only those … exits 0 if every conflict … was resolved".
- Sketch (UNTESTED; pins from `pr-set.json` at fork master `d20fe006`; Inkling-relevant pins only):
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout b12572   # or newer tag
git remote add unsloth https://github.com/unslothai/llama.cpp
git fetch unsloth pull/378/head pull/389/head pull/390/head pull/385/head pull/386/head
git fetch origin pull/32218/head
git merge --no-edit e65c374cbe2e392323124453ebf8c0a3aee25aea   # #378 Inkling 1 + banded op
git merge --no-edit 78d779424d83e17a450807fe42e28445510134b4   # ggml-org#32218 DSpark
git merge --no-edit 6196d9802e0757a5218f16f91d9a6830793ba800   # #389 looped layers
git merge --no-edit 8aa2f23f6bbe0b2d23eb3ff676f318f96111d591   # #390 MTP/DSpark fixes
git merge --no-edit 8825dc242d5fc111316fa83faf1c674aa1cc1857   # #385 chunked rel-bias
git merge --no-edit 523e46559b1e4a538e8c4e6c40d4de3b59fb8bd4   # #386 banded FA rel-bias
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release   # 120 -> 120a automatically
cmake --build build --config Release -j --target llama-server llama-bench llama-cli
```
- Alternative: wait for the next nightly prebuilt. The previous one was published 02:00 UTC; GUESS: the next one around 21 Nov 02:00 UTC. Then confirm `merged_prs` contains 385 and 386 in its `llama-prebuilt-manifest.json`.
- #392's "Not covered" list: ROCm/Vulkan/macOS/Windows/ARM, tags after b12590, "Real-weight long-context quality past 64K", "No throughput A/B".

### 2.7 Proposed launch for the 24 GB card (my synthesis, not from a source)
```bash
# current prebuilt (no #385/#386): keep ctx modest because of the dense-bias compute buffer
./llama.cpp/llama-server \
  -m Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -md Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99 \
  --jinja --ctx-size 32768 --n-gpu-layers 99 --parallel 1 -fa on \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --reasoning-effort high \
  --host 0.0.0.0 --port 8080
# with #385+#386: same, f16 KV (banded path needs unquantized K/V), try --ctx-size 65536..131072
```
- **ESTIMATE of the VRAM budget.**
  - KV (f16) ≈ **32 KiB/token**: 8 global-layer visits (layer 5, layers 11 and 17 × 3 passes, layer 23) × 8 KV heads × 128 × 2 (K,V) × 2 B. Cross-check: Quidow's q8_0 KV was 2 × 2176 MiB at 262,144 ctx, which is about 17 KiB/token at q8_0.
  - SWA visits (40) are window-bounded (~1024 + ubatch per sequence), about 0.25 GiB.
  - Weights 16.4 GiB + drafter 0.37 GiB + KV 1 GiB per 32K.
  - Compute buffer with #386 at `-fa on`: 0.8 GiB at 64K. Without #386 at `-ub 512`: about 3 GiB at 32K, about 6.5 GiB at 64K.
  - So 64K fits with #386 (~20.5 GiB); without it, stay at about 32K or lower `-ub`.
- Benchmark plan:
  - `llama-bench -m … -fa 1 -ngl 99 -p 512,4096 -n 128 -d 0,16384,32768`.
  - Server DSpark acceptance: read the server log stats.
  - Compare `--spec-draft-n-max 3` against 5 and 7, and greedy against probabilistic drafting.

## 3. Other engines

| Engine | Inkling 2 Mini status (20 Nov) | sm_120 consumer Blackwell | Fit on 24 GB |
|---|---|---|---|
| **llama.cpp (Unsloth fork prebuilt ≥ b12568)** | Works, with DSpark. Loads the Unsloth GGUFs. | CUDA 12/13 builds incl. arch 120→120a | Yes (best option) |
| **llama.cpp upstream master** | #32694 merged 22:01 UTC, untagged. Needs ggml-org GGUFs. No DSpark (#32218 open). No banded/chunked rel-bias. | yes | Yes, with modest ctx |
| **vLLM** | PR #69028 open (WoosukKwon, 20 Nov). Image `vllm/vllm-openai:inkling-2-mini`. Recipe says "Requires vLLM >= 0.35.0 (not released yet — nightly wheel)". | Recipe hardware: B200/GB200/B300/GB300, H100/H200, DGX Spark. PR claims "DGX Spark (SM120/SM121)". RTX 50 not listed. | Unlikely (GUESS) |
| **SGLang** | PR sgl-project/sglang#51926 open. Images `lmsysorg/sglang:inkling-2-mini`. | **Verified RTX 5090 (32 GB) recipe**. SM120/121: "Run experts on native NVFP4 and MXFP8 grouped GEMMs" | 32 GB recipe caps ctx at 65536, or 32768 with DSpark, so 24 GB is GUESS: no or tiny ctx |
| TokenSpeed | lightseekorg/tokenspeed#3682 open. Recipe is TP4 on 4× MI350X. | — | no |
| NVIDIA Dynamo | Listed by TM; no specifics found | — | — |
| TensorRT-LLM | Nothing for Inkling 2. Only #16507 "[New Model]: thinkingmachines/Inkling" (Inkling 1, Jul 2026, open) | — | — |
| Ollama | `ollama run inkling-2-mini` (pre-release `OLLAMA_VERSION=0.40.17-rc3`). Tags `latest`, `26b-a5b`, `26b-a5b-nvfp4` (MLX), 20 GB. "Requires a Mac with 32GB+ memory." TM: "any Mac … with at least 32GB RAM via Ollama". | Not stated for CUDA | GUESS: no CUDA path today |
| LM Studio | Nothing found | — | — |
| MLX | HF blog: "We upstreamed MLX support to the mlx-lm project". mlx-lm PR #2086 "Add Inkling 2 Mini model" open (20 Nov 21:39). Uses native nvfp4+mxfp8. | Apple only | — |
| ik_llama.cpp | Only #2211 (Inkling 1 request, closed Jul). No Inkling 2. | — | — |
| ExLlamaV3 | No issues or PRs mentioning Inkling | — | — |
| HF transformers | Supported (`AutoModelForMultimodalLM`). Open bug transformers#51047: bf16 vision tower fails on image inputs (pixel_values dtype). HF discussion #1: without top-level `dtype`, it loads as float32 (~105 GB). | slow reference | no |

### 3.1 vLLM details
- Recipe https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini ("Updated 2026-11-20", vllm-project/vllm@b13eb01). Default (GB200):
```bash
vllm serve thinkingmachines/Inkling-2-Mini \
  --tensor-parallel-size 1 \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```
- DGX Spark with tool calling (`.md?hardware=dgx_spark_gb10&features=reasoning,tool_calling,spec_decoding`):
```bash
vllm serve thinkingmachines/Inkling-2-Mini \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```
- Blog https://vllm.ai/blog/2026-11-20-inkling2-mini (Inferact, TM, NVIDIA):
  - Per-pass caches are registered as extra attention layers ("48 KV caches and 48 conv-state caches").
  - Message reads and controllers are fused; the merge runs in FP32.
  - Variable-loop checkpoint: `--hf-overrides '{"text_config": {"loop_num_passes": 2, "loop_share_cache": true}}'` ("rejected on fixed-loop checkpoints").
- PR #69028 validation (GB200 TP1):
  - GSM8K 97.5%, DSpark **mean acceptance length 3.55** (Rust frontend 3.57).
  - At 51K ctx, verify steps of 1/8/32/64 requests take 5.86/10.36/21.00/34.85 ms; 8K-token prefill 116.1 ms.
  - "~4,400 / 3,200 / 2,100 output tok/s per GPU at 100 tok/s per user with 32K / 64K / 128K-token sessions".
- **sm_12x history in vLLM** (Inkling family):
  - #51405 (Aug): Inkling 1 on SM120: "tml_fa4 attention lacks paged-KV support".
  - #51560 (open): routes SM12x to the Triton fallback; also found a Lamport collective hang over PCIe.
  - Issue #69012 (20 Nov, Inkling 2 Small on GB10): on SM12x "Inkling 2 takes the Hopper path: Triton attention, Humming expert GEMMs (W4A16/W8A16)". The router `k_group_partials` needs 196,868 B of shared memory from 2,048 tokens per step (SM12x allows 101,376 B), so it dies in warmup unless `max_num_batched_tokens < 2048`.
  - #69021 (open) fixes that; per a comment on #69028 (hclsys), #69028 routes SM120 to a split kernel instead.
  - **GUESS:** an RTX 5090 Laptop would take the same SM12x path as GB10, but nobody has verified it, and 24 GB minus about 20.2 GB of weights leaves very little KV.

### 3.2 SGLang details
- Cookbook https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini: "Inkling-2-Mini support is not in an SGLang release yet. Install from its pull request, sgl-project/sglang#51926, or use the `inkling-2-mini` images".
```bash
pip install 'git+https://github.com/sgl-project/sglang.git@refs/pull/51926/head#subdirectory=python'
docker pull lmsysorg/sglang:inkling-2-mini
```
- Verified **RTX 5090** recipes (extracted from the page's config, gsm8k 93.63% balanced / 93.78% DSpark):
```bash
# Balanced
sglang serve --model-path thinkingmachines/Inkling-2-Mini --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 \
  --page-size 128 --context-length 65536 --grammar-backend xgrammar --enable-multimodal \
  --reasoning-parser inkling --tool-call-parser inkling2 --host <ip> --port <port>
# DSpark
SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
sglang serve --model-path thinkingmachines/Inkling-2-Mini --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 \
  --page-size 128 --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --context-length 32768 \
  --max-running-requests 4 --grammar-backend xgrammar --enable-multimodal \
  --reasoning-parser inkling --tool-call-parser inkling2 --host <ip> --port <port>
```
- Configuration tips quoted from the cookbook:
  - "RTX 5090 (32 GB) caps the context at 65536 tokens for Balanced and 32768 for DSpark to fit its KV pool."
  - "with the FA4 attention backend and the default BF16 GEMM backend, which on these GPUs adds small-batch decode GEMVs."
  - "Batch-size-1 decode … takes about as long per token as on Inkling-2-Small, because both models make 48 layer visits per token."
  - "`--cuda-graph-backend-prefill breakable` crashes on the first replay."
  - "Keep EP equal to TP".
- PR #51926 (SM120/121):
  - "Serve the looped checkpoint and MTP speculative decoding; fit the loop controller in shared memory. Run experts on native NVFP4 and MXFP8 grouped GEMMs. Run small-M decode GEMMs and the FP32 LM head on GEMV kernels."
  - NVFP4 MegaMoE zero-pads intermediate 1152→1280.
  - DSpark mean accept length 3.93 on GB300 and 4.07 on H200 (gsm8k-200).
- HF blog SGLang command (B300 / "run it on `SM103`"):
```bash
python -m sglang.launch_server --model-path thinkingmachines/Inkling-2-Mini --served-model-name inkling \
  --attention-backend fa4 --bf16-gemm-backend torch --dtype bfloat16 --tp 1 --page-size 128 \
  --grammar-backend xgrammar --host 0.0.0.0 --port 30000
# + --speculative-algorithm DSPARK --context-length 131072
```

### 3.3 Thinking Machines' own stack
- Model card "Required software" lists:
  - HF (https://hf.co/blog/inkling2mini)
  - SGLang
  - vLLM
  - TokenSpeed
  - NVIDIA Dynamo
  - Unsloth
  - llama.cpp
  - Llama App
  - "Ollama and Exo Labs, on Apple silicon"
- Required hardware: "single checkpoint of about 20GB, in mixed NVFP4 and MXFP8"; "1x NVIDIA DGX Spark; Apple silicon devices with 32GB or more memory; Other GPUs and platforms are possible, with 32GB or more of VRAM recommended."
- There is no reference inference server repo from TM. Tinker hosts the model; `tml-renderers` 0.4.2 (PyPI, 18 Nov) renders TMLv0, with an `Inkling2` renderer for Inkling 2 Small. tinker-cookbook "Release 2026-11-20" adds Mini metadata.
- Cookbook skill (`skills/inkling/SKILL.md`):
  - "Sample and run evals at `temperature=1.0` … Lowering it is not a substitute for lowering effort."
  - "`TmlV0Renderer` does not support assistant prefill — pass complete messages and let the model open its own turn. Always pass `renderer.get_stop_sequences()`."
  - "high effort can need 16k+ tokens".
- Model card limitations: "sometimes became stuck in long reasoning loops … We recommend setting limits on output tokens and agent turns". "Setting reasoning effort to its minimum does not fully disable reasoning." "Support for looped models in local runtimes is new, and speed varies by runtime and hardware."
- Artificial Analysis: "~152K output tokens per Intelligence Index task". Decode speed therefore dominates wall time; effort matters.

## 4. Published speed numbers (no RTX 5090 Laptop or 4090 numbers exist yet)

| Setup | Number | Source |
|---|---|---|
| 2× RTX 3090, llama.cpp b12568, UD-Q8_K_XL, layer split, `-ub 128`, q8_0 KV | "Decode is ~25 t/s on a short prompt" | HF unsloth discussion #2 (Quidow, 20 Nov 21:40 UTC) |
| Desktop RTX 5090 32 GB, Unsloth Studio, Q4_K_XL, 132K ctx, q8 KV | experts of 47 layers offloaded to CPU, "not usable" | same thread (Windsage) |
| B300, SGLang, 1024 in / 1024 out, random | c=1: 33.6 → **147.8 tok/s** with MTP (TPOT 29.7 → 5.2 ms, 4.4×); c=4: 126.8 → 534.6; c=16: 434.5 → 1,620.5; c=64: 1,319.9 → 4,058.8 | HF blog chart `mtp-benchmark.png` |
| GB200 TP1, vLLM, forward only, 4K ctx (varloop table) | decode step bs1: 1 pass 1.51 ms, 2 passes 2.67, **3 passes 3.85 ms**; bs32 3 passes 8.11 ms. KV capacity 352K / 233K / 175K tokens | vLLM blog |
| GB200 TP1, vLLM, DSpark, 51K ctx | 1-request verify step 5.86 ms; 8K prefill 116.1 ms | vLLM #69028 |
| 4× MI350X, TokenSpeed, DSpark + monokernel | 467 tok/s/user at c=1 (fixed loop), 3.59 tokens per verify step | tokenspeed #3682 |
| DGX Spark | Stanford intelligence-per-joule 0.703 at MXFP8, low effort. No tok/s found. One search-engine summary claimed "~75 tok/s on DGX Spark" with no primary source: **unverified** | TM blog |
| TM "decoding speed" chart | "theoretical ceiling at 614 GB/s with BF16 weights and batch size one, including repeated reads across loops" (values are in a chart image, not text) | thinkingmachines.ai/news/inkling-2-mini |
| DSpark acceptance | llama.cpp: 643/1120 drafted accepted (greedy). vLLM: mean acceptance length 3.55 (7 tokens, probabilistic, T=0). SGLang: 3.93 (GB300) / 4.07 (H200). TokenSpeed: 3.59. TokenSpeed: "The checkpoint sets no draft width, so DSpark proposes three tokens per round" | listed above |

- **GUESS for the laptop:** a bandwidth ceiling of about 896 GB/s ÷ (5.4B weight reads/token × ~0.56 B at NVFP4/Q8 mix ≈ 3 GB) ≈ 300 tok/s theoretical. Real llama.cpp decode will be far lower; the only consumer data point is ~25 t/s on 2× 3090 with Q8_K_XL. Measure it; do not plan on a number.

## 5. Parameter-count discrepancies (just so we quote consistently)
- TM model card and blog: "26.4B, 3.4B active … 5.4B effective active parameters per token" (each extra pass adds about 1.0B).
- Unsloth HF README copy: "26.2B, 3.4B active". Unsloth docs: "26.4B MoE (5.4B active)".
- vLLM: "26B total and 3.5B active". AA: "uses 3.1B unique weights per text token".
- HF repo: `model-00001-of-00001.safetensors` is 19,526,019,168 B; `mtp.safetensors` is 635,801,416 B.

## 6. Chat template, tool calls, effort, stop tokens (OpenAI-compatible server checklist)
Source: `thinkingmachines/Inkling-2-Mini` `chat_template.jinja` (6,868 B). It is **byte-identical** to the template embedded in the Unsloth GGUF. Also `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json` and `config.json`.

- **Special tokens:**
  - 199999 `<|endoftext|>` (pad)
  - 200000 `<|message_user|>`
  - 200001 `<|message_model|>`
  - 200002 `<|message_system|>`
  - 200003 `<|message_tool|>`
  - 200004 `<|content_text|>`
  - 200005 `<|content_image|>`
  - **200006 `<|content_model_end_sampling|>` = EOS** (`config.eos_token_id`, `generation_config.eos_token_id`, `special_tokens_map.eos_token`)
  - 200008 `<|content_thinking|>`
  - 200010 `<|end_message|>`
  - 200022 `<|content_tool_error|>`
  - 200024 `<|content_xml|>`
  - 200028 `<|begin_of_text|>`
  - 200049 `<|content_invoke_tool_json|>`
  - 200054 `<|unused_200054|>` (image placeholder)
  - 200057 `<|content_invoke_tool_text|>`
- **Stop handling:** an assistant turn contains several blocks, each closed by `<|end_message|>`. The turn ends with `<|content_model_end_sampling|>`. **Stop only on 200006, never on `<|end_message|>`.**
- `generation_config.json`: `{"do_sample": true, "temperature": 1.0, "eos_token_id": 200006, "pad_token_id": 199999}`. There is no top_p/top_k, so transformers' default top_k=50 applies, which explains ggml-org's GGUF `top_k=50`; Unsloth recommends top_k 0.
- **Prompt format:**
  - Tools first: `<|message_system|>tool_declare<|content_xml|>` + `tools|tojson(sort_keys=true, separators=(",",":"))` + `<|end_message|>`. Each spec is `{description,name,parameters,type}`.
  - Effort system message, inserted **before the first non-system message**: `<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>`. If omitted, the default is 0.9. A value of 0.0 renders as "0".
  - Messages: `<role_token>[name]<|content_text|>…<|end_message|>`. Images are `<|content_image|><|unused_200054|><|end_message|>`, for user and tool messages only. Audio is rejected.
  - Assistant history: `<|message_model|><|content_thinking|>{reasoning_content}<|end_message|>`, then `<|message_model|><|content_text|>…<|end_message|>`, then for each tool call `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…sorted keys…}}<|end_message|>`, then `<|content_model_end_sampling|>`. These are wrapped in `{% generation %}`.
  - Tool results: `<|message_tool|>NAME<|content_text|>…<|end_message|>`. The name comes from `message.name` or is resolved via `tool_call_id` against earlier assistant `tool_calls`.
  - **No generation prompt is appended.** The model opens its own `<|message_model|>`; Tinker: "does not support assistant prefill".
  - The template **raises** if tool-call `arguments` is a JSON string: "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream". The server must parse OpenAI's string arguments before rendering multi-turn tool histories. GUESS: llama.cpp's jinja caps handle this, but verify with a 2-turn tool test.
  - Unknown roles, unknown effort strings and effort values outside [0, 0.99] raise. llama-server answers these with HTTP 400 (`reasoning_effort_rejected` in `/props`).
- **Reasoning effort map:** `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9 (default), `xhigh` 0.99, `max` 0.99, or any number in [0.0, 0.99].
  - transformers: `apply_chat_template(..., reasoning_effort="medium")`.
  - llama-server: `--reasoning-effort LEVEL` (env `LLAMA_ARG_REASONING_EFFORT`), or per request `reasoning_effort` or `chat_template_kwargs`. Per the llama-server README, `reasoning_effort: "none"` "disables reasoning/thinking"; otherwise it is passed to the template.
  - GUESS: numeric efforts must go as JSON numbers via `chat_template_kwargs`, because a string "0.35" would raise "Unknown reasoning_effort".
  - Related llama-server flags: `--reasoning-budget N`, `--reasoning-format`.
- **Response parsing:**
  - The upstream llama.cpp parser (`common/parsers/inkling.cpp`, #32381) handles thinking, text and `<|content_invoke_tool_json|>` blocks and parallel calls. The Unsloth prebuilt inherits it from its upstream base.
  - vLLM: `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice`.
  - SGLang: `--reasoning-parser inkling --tool-call-parser inkling2`.
  - TM's `tokenizer_config.json` `response_template`: reasoning_content opens on `(?:<\|message_model\|>[^<]*)?<\|content_thinking\|>`, content opens on `<\|content_(?:text|tool_error|invoke_tool_text)\|>`, tool_calls open on `<\|content_invoke_tool_json\|>` with JSON `{name,args}` mapped to `function.name` and `function.arguments`. Every block closes on `<|end_message|>`.
- Known parser bugs elsewhere (Inkling family):
  - vLLM #49865 ("outputs `<|end_message|>`" in non-reasoning mode)
  - vLLM #50512 (tool call leaks as content in multi-turn streaming)
  - vLLM #68692 (structured output with the reasoning end at a tool-call opener)
  - Dynamo #18951 (SGLang processor bypasses the Inkling parser for guided JSON)

## 7. Sources (all accessed 20 Nov 2026)
- Unsloth guide: https://unsloth.ai/docs/models/inkling-2-mini
- Unsloth GGUF repo and READMEs: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF (`dspark/README.md`, `Shard_Rewrite/README.md`). Discussions: /discussions/2 ("Instructions to run"), /discussions/6 ("failed to load model")
- TM repo: https://huggingface.co/thinkingmachines/Inkling-2-Mini (README, chat_template.jinja, config.json, tokenizer_config.json, generation_config.json; discussions /1 dtype)
- ggml-org GGUFs: https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF
- Unsloth releases: https://github.com/unslothai/llama.cpp/releases/tag/b12568-mix-8eebad4 and …/b12572-mix-8eebad4 (`llama-prebuilt-manifest.json`). pr-set: https://github.com/unslothai/llama.cpp/blob/master/scripts/unsloth/pr-set.json
- Unsloth PRs: https://github.com/unslothai/llama.cpp/pull/378, /385, /386, /389, /390, /391, /392
- Upstream PRs: https://github.com/ggml-org/llama.cpp/pull/32694 (merged), /32695, /32218, /32217, /32381, /32657, /32268, /32669, /32016, /25731, /32187
- vLLM: https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini (+ `.md`/`.json`), https://vllm.ai/blog/2026-11-20-inkling2-mini, https://github.com/vllm-project/vllm/pull/69028, /69021, /51560, issues /69012, /51405
- SGLang: https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini, https://github.com/sgl-project/sglang/pull/51926
- HF blog: https://huggingface.co/blog/inkling2mini (incl. chart https://huggingface.co/buckets/huggingface-projects/inkling-2-mini-release-assets/resolve/mtp-benchmark.png)
- TM announcement: https://thinkingmachines.ai/news/inkling-2-mini/
- TokenSpeed: https://lightseek.org/tokenspeed/recipes/models#inkling-2-mini, https://github.com/lightseekorg/tokenspeed/pull/3682
- Ollama: https://ollama.com/library/inkling-2-mini
- MLX: https://github.com/ml-explore/mlx-lm/pull/2086
- Tinker: https://github.com/thinking-machines-lab/tinker-cookbook (skills/inkling/SKILL.md), https://pypi.org/project/tml-renderers/
- Artificial Analysis: https://artificialanalysis.ai/articles/inkling-2-mini
- llama.cpp server flags: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md, common/arg.cpp, common/speculative.cpp, ggml/src/ggml-cuda/CMakeLists.txt
