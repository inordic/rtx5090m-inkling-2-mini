# 4. Decode speed: Inkling 2 Mini, one request, RTX 5090 Laptop (night 2, 21–22 Nov 2026)

Scope: single-stream decode on our container (GB203, 82 SMs, 24 GB GDDR7, 896 GB/s, 175 W cap, sm_120a) with
NInfer-all 395ce8b + our two patches. Sources: NInfer's own source and docs at the pinned commit (read
on our container in `/opt/src/ninfer-all`), our GGUF headers, live `nvidia-smi` on our container, and the papers, PRs
and posts linked in §5. Anything inferred and not measured is marked **GUESS**.

## 0. Short answer

- **We are at the engine's GB203 envelope, not misconfigured.** The author's table has two cards on the
  same die (82 SMs, 896 GB/s): RTX PRO 4500 Blackwell at 200 W decodes 125.5 tok/s, its Server Edition
  at 165 W 112.4 tok/s. We measure 122.4 tok/s (`ninfer_bench` tg128, IQ4_XS, device experts) and
  112 tok/s for the 1M unit (Q4_K_XL, host experts).
- **The bandwidth floor is higher than ~3 GB.** Summed from the GGUF headers, one token reads
  3.76 GB with IQ4_XS and 4.01 GB with Q4_K_XL. The attention is Q8_0 (1.35 GB, 36%), the head is
  Q6_K/Q8_0 (0.38/0.49 GB) and the FP32 loop controllers add 0.23 GB. That gives a floor of
  4.20/4.47 ms, so we run at **1.95–2.0x the floor** (not 2.4x). Effective bandwidth is 460 GB/s (51%).
- **Where the rest goes:** about 1,400 dependent kernels per token (counted statically from
  `executor.cpp`; check with nsys). The ~3 ms above an 85%-efficient byte stream works out to about
  2 µs per kernel. That is the usual graph-replay launch, ramp and tail cost. The SGLang cookbook says
  the same about this model: bs1 decode "takes about as long per token as on Inkling-2-Small, because
  both models make 48 layer visits per token".
- **Levers, by evidence:**
  - Fewer or overlapped launches. llama.cpp's PDL gave +13–22% tg128 on small-active MoEs on an
    RTX PRO 6000. Its fusion work gave +27–43% on a desktop 5090.
  - Speculation, which amortizes the fixed cost. DSpark gives 1.06–1.07x on the GB203 siblings on a
    greedy essay. Code gains more, and prose at T=1.0 gains about 1.0x.
  - Fewer bytes: attention Q8_0 to Q6_K saves 0.31 GB per token.
- **Thermals:** this box runs at its thermal target under sustained load. At 21:23 UTC (another job was
  running on the GPU) it read 87–90 °C with SW Thermal Slowdown active, SM 2.1–2.2 GHz, 148–160 W of
  174.95 W, and memory at the full 14,001 MHz. Decode-time clocks are not measured yet.

## 1. What bounds single-stream decode here

### 1.1 Bytes per token (GGUF headers; `bench/gguf_tok.py`, run with /opt/venv-ninfer)

Visits: layers 0–5 once, 6–17 three times and 18–23 once (48). Experts are top-8 of 128. The FP32
tensors are counted as NInfer stores them (sinks are converted to FP32). Controllers are read on core
passes 2 and 3 only.

| Item | IQ4_XS (736K unit) | Q4_K_XL (1M unit) |
|---|---:|---:|
| Routed experts, 8 per visit (NVFP4 in layers 0–19; 20–23: Q5_K/Q5_0/IQ4_XS/IQ4_NL vs Q8_0) | 1,737 MB (46%) | 1,847 MB (46%) |
| Attention q, gate, rel, k, v, out (28.5 MB a visit at Q8_0; IQ4_XS has Q6_K in some) | 1,346 MB (36%) | 1,369 MB (34%) |
| LM head 201,024 × 2304 | 380 MB, Q6_K (10%) | 492 MB, Q8_0 (12%) |
| Loop controllers, FP32 (4 sets × 2.36 MB × 12 layers × 2 passes) | 227 MB (6%) | 227 MB (6%) |
| Router FP32 (1.18 MB a visit), sinks, K/V taps | 72 MB (2%) | 72 MB (2%) |
| **Total** | **3,762 MB → 4.20 ms → 238 tok/s ceiling** | **4,007 MB → 4.47 ms → 224 tok/s** |

Per visit that is about 66 MB, or 74 µs at peak. The measured visit takes about
(8.17 − 0.5 head) / 48 ≈ 160 µs, so the gap is about 86 µs over ~29 kernels, roughly 3 µs each.

### 1.2 Kernels per token (static count from `src/models/inkling2/executor.cpp` `visit()`, t = 1)

| Step of one visit | Launches |
|---|---:|
| Q, gate, relative products (3 separate `vector_product` calls, Q8_0) | 3 |
| K, V products | 2 |
| sinks GEMV (FP32) | 1 |
| K/V tap GEMVs (the 8 full-attention visits only) | (2) |
| `query_post`, `kv_post` | 2 |
| attention + split combine (sliding: 16 splits; full: our env 128) | 2 |
| output product | 1 |
| residual + FFN-input depth mix (`residual_split` + 2 `mix_split_rows`) | 3 |
| MoE: router GEMV, `route_sorted` (1 block), memset of the fixed-point sum, gate_up, SiTU, quantize, down | 7 |
| residual + next visit's attention mix | 3 |
| **Per visit** | **≈24 (26 on full visits)** |
| Core passes 2–3 (24 visits): message mix 2 + attention controllers 4 + FFN controller 4 | +10 |
| Host experts (`--expert-residency host`): `split_routes`, GPU wait on a host mailbox (`wait_phase<<<1,1>>>`), a second compute stage | +≈7 (GUESS) |

Totals: about **1,410 kernels per token with device experts** (48 × 24 + 16 + 240 + head and embed),
and **≈1,750 with host experts** (GUESS). Divided into 8.17 ms, that averages 5.8 µs per kernel. For
comparison, Hazy counts "around a hundred" kernels for a Llama-1B forward pass. gpt-oss-20B has 24 layers
(GUESS: roughly 15 nodes each). This model's launch count is unusually high because of the 48 visits
and the split one-warp kernels. Those split kernels were a deliberate trade: on a 3090 they took
decode from 88.9 to 111.4 tok/s by spreading one-block kernels over the SMs (inkling2.md "What runs").

About 10 of the ~24 launches per visit move less than 3 MB each (K and V at 2.5 MB, rel at 0.94 MB,
the router, sinks, controllers and route). A 2.5 MB read takes 2.8 µs at 896 GB/s, which is the same
order as the launch and DRAM round trip. **GUESS:** these kernels reach 50% bandwidth or less. The
expert (24 + 12 MB a visit) and head (380–492 MB) GEMVs should stream at 80% or more; llama.cpp's
MMVQ reaches about 80% of speed of light on gpt-oss-20B (#17621).

### 1.3 Cross-card evidence (NInfer-all 2026-11-21 table, IQ4_XS, decode 128, device experts; × 3.762 GB)

| Card | Power | Bandwidth | tok/s | Effective GB/s | % of peak |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (desktop, 170 SMs) | 575 W | 1,792 | 182.1 | 685 | 38% |
| RTX PRO 6000 Blackwell WS (188 SMs) | 600 W | 1,792 | 178.4 | 671 | 37% |
| RTX 4090 | 450 W | 1,008 | 140.1 | 527 | 52% |
| RTX PRO 4500 Blackwell (GB203, 82 SMs) | 200 W | 896 | 125.5 | 472 | 53% |
| **RTX 5090 Laptop (ours, ninfer_bench)** | ≤175 W | 896 | **122.4** | 460 | 51% |
| RTX PRO 4500 Blackwell Server (GB203) | 165 W | 896 | 112.4 | 423 | 47% |
| RTX 3090 | 350 W | 936 | 112.0 | 421 | 45% |
| A100-SXM4-80GB (1.41 GHz) | 400 W | 2,039 | 107.1 | 403 | 20% |

- **The A100 has 2.2x the 3090's bandwidth and decodes slower.** Doubling bandwidth from the 4090 to
  the 5090 gives only 1.30x. So a large share of the step does not scale with bytes; it scales with
  clock and launch latency.
- **Same die, different power: +11.7%** (165 W → 200 W, 112.4 → 125.5). That is direct evidence that
  GB203 decode is clock- and power-sensitive.
- **GUESS (two-term fit):** with GEMVs at about 85%, bytes take about 4.9 ms on our card and the fixed
  part about 3.2 ms (40%). That part is roughly 2.3 µs per kernel × 1,400.
- **Datacenter engines are further from their floors on this model.**
  - vLLM on GB200, bs1, 3 passes: a 3.85 ms decode step, about 260 tok/s on 8 TB/s HBM.
  - SGLang on B300 at c=1: 33.6 tok/s without MTP, 147.8 with it.
  - TokenSpeed's "monokernel" on 4× MI350X: 467 tok/s per user with DSpark.
  - Sources are in our `research/engines.md` §4. These show that at bs1 this model is bound by
    latency and launches, not by size.
- The 1M unit's 112 vs 122 tok/s splits into two parts: Q4_K_XL reads 0.245 GB more (about 0.3 ms,
  ~3%), and the host-expert path adds about 0.45 ms (~5%; GUESS). That second part is
  `ExpertDelivery::begin()`, which runs `split_routes` and then a GPU spin on a host-answered mailbox on
  every visit, even when every expert is cached. NInfer measured the same gap on a 3090: host
  100.3–100.8 vs device 109.7 tok/s with 100% cache hits (inkling2.md "Expert residency").

### 1.4 Routing, gather and the LM head

- **Routing:** an FP32 router GEMV (1.18 MB), a one-block sorted top-8 route kernel and a
  `cudaMemsetAsync` of the 2^-32 fixed-point sum run every visit: 3 serial small nodes × 48.
  **GUESS:** 0.3–0.45 ms per token (4–5%). The gather is already per-expert: pairs are sorted by expert,
  so each routed expert's rows are read once, including in verification rows.
- **LM head:** 10–12% of the bytes, read by one GEMV over 380–492 MB (~0.45–0.55 ms). The 201K vocab
  matters mainly for DSpark: each round also runs the target head for the drafts plus the Markov
  `markov_w1` (256 × 201,024 BF16, 103 MB).
  - Pruning the target head's vocabulary is not lossless at T=1.0 (the softmax normalizer needs every
    logit).
  - The lossless options are fewer bits (requantization) or pruning the draft head only (FR-Spec, §2.3).
  - NInfer's `--lm-head-q6/--lm-head-q4` exist for the Qwen3.5 family only (grep: no Inkling use).
- **Attention at short context:** negligible bytes (KV of ≤1K tokens), but it costs 2 launches per
  visit. Our unit forces 128 full-attention splits (`NINFER_INKLING_DECODE_SPLITS=128`), which was
  tuned at 124K. At short context, 128 splits may cost a little against the default
  2 × 82 / 8 = 20 (**GUESS** ≤1–2%).

## 2. Techniques that raise single-stream decode, with measured gains

### 2.1 Launch overhead and fusion

- **Programmatic Dependent Launch (PDL), llama.cpp #22522 (merged 20 May 2026).** tg128 on an
  RTX PRO 6000, master → PDL:

  | Model | Before | After | Gain |
  |---|---:|---:|---:|
  | gpt-oss 20B | 332.05 | 376.31 tok/s | +13% |
  | Nemotron-H 31B-A3.5B | 274.07 | 325.74 | +19% |
  | Qwen3.5 35B-A3B | 191.59 | 233.26 | +22% |
  | Llama 3B | | | +8% |
  | Qwen3.5 27B dense | | | +3% |
  | Llama 70B | | | +0% |

  - On a DGX Spark (273 GB/s) the gains were +2–6%. The more latency-bound the model (small active,
    many launches), the bigger the gain.
  - **CUDA semantics:** without an explicit trigger, the dependent launches only when all primary
    blocks exit. `cudaGridDependencySynchronize()` waits for completion and the flush of results. PDL
    works in captured graphs. It needs CC ≥ 9.0, which sm_120 meets (CUDA guide §4.5).
  - **NInfer status:** NInfer has the machinery (`src/core/pdl.cuh`: `launch_consumer`, `enter()`,
    `enter_streaming()`, used by its NVFP4/FP8 native routes). However:
    - Our build is the compat path (`NINFER_SM8X_COMPAT`), where `NINFER_PDL_ACTIVE` is off unless
      built with `-DNINFER_PDL=ON` (CMakeLists.txt l.135–151; our CMakeCache has `NINFER_PDL=OFF`).
    - None of the Inkling kernels (`kernels.cu`, 38 `__global__`) or the GGUF vec/MoE launches
      (`ggml_bridge_vec.cuh` l.882/1057) go through `pdl::`, so turning on the flag alone changes
      nothing for Inkling (GUESS: ~0%).
  - **GUESS for us:** +5–15% from enrolling the decode-graph kernels. It sits between Spark and
    PRO 6000 by bandwidth, but our launch count is about 4x gpt-oss's.
- **Fusions and concurrent streams in llama.cpp (discussion #17621):**
  - GEMV+add fusion, gate/up GLU fusion, top-k MoE fusion, RMSNorm+mul(+add), add chains, softcap, and
    Q/K/V on concurrent streams (`GGML_CUDA_GRAPH_OPT=1`).
  - Together, tg128 on a desktop 5090: Qwen3-30B-A3B 246.96 → 352.06 (+43%), gpt-oss-20B 329.23 →
    419.14 (+27%, about 80% of speed of light). On a 4090: +37% / +17%.
  - No single PR gave more than 10%. The author notes "fusion helps most at high memory bandwidth and
    less at low". One GB10 user saw −11% with `GRAPH_OPT=1`, so measure it.
  - **Inkling candidates:**
    - Q/gate/rel/K/V as one launch, or concurrent graph branches (saves ~4 serial nodes × 48).
    - Router GEMV + top-k + zeroing in one kernel.
    - SiTU + quantize in the gate_up epilogue. NInfer already has such a fused decode MoE
      (`moe_decode_prep/up/down` in `ggml_bridge`), but it is hard-wired for Gemma 4 (k 2560,
      width 640, top 10, SiLU/GELU) and Inkling does not use it.
    - **GUESS:** 4–8% together.
- **Megakernels:**
  - Hazy Research's Llama-1B megakernel reached 78% of H100 bandwidth vs at most 50% for vLLM/SGLang.
    It was more than 1.5x faster than SGLang on H100 and B200, and under 680 µs per forward pass on a
    B200. They measured 1.3 µs (graph) to 2.1 µs (stream) per dummy launch and assume about 5 µs of
    stall per kernel.
  - MPK (OSDI '26): 1.0–1.7x over SGLang/vLLM end to end (the README claims 1.2–6.7x).
  - The idea fits Inkling's ~1,400 small serial kernels best of all, but it is weeks of work. It is
    not for tonight.
- **CUDA graphs:** NInfer already replays one graph per batch size per token (`run_graph`). The host
  per-token work is three small H2D copies, the launch, sampling and the D2H copy. **GUESS:** under 1%,
  so device-side loops (conditional nodes) are not worth it.

### 2.2 Fewer bytes

- **Attention Q8_0 → Q6_K:** −0.31 GB per token (−8% of bytes). **GUESS:** +4–5% decode. Unsloth's
  own IQ4_XS already uses Q6_K for some attention tensors (layers 5, 19, 20, 23 in the header dump),
  which suggests the format is acceptable there. Q5_K would save −0.48 GB (GUESS +6–7%) with more risk.
  Quality gate: KLD against the current artifact within the 0.009 noise floor (REPORT-DRAFT).
- **Head Q8_0 → Q6_K (Q4_K_XL only):** −112 MB, about +1.5%.
- **FP32 controllers to BF16:** −113 MB (+~2.5%). This is a kernel change in `gemm_f32_batch`, low
  priority.

### 2.3 Speculative decoding

- **NInfer DSpark on Inkling (inkling2.md "Measurements", RTX 3090):**
  - Greedy: essay 1.14x, Python 1.41x, 5.7K-token document question 1.26x.
  - **T=1.0:** essay 0.99x/1.05x (two seeds), Python 1.24x.
  - Tokens per round: 1.46–1.90 (essay), 2.34–2.68 (Python).
  - With older kernels, fixed width 3 and no floor gave 0.87–0.95x on sampled essays and width 1 gave
    1.06–1.12x. Floor 0.5 + adaptive width added 0.9–5.3%. 7 drafts at floor 0.6 gave 94.9 vs 106.3
    tok/s for 3 drafts.
  - Context lookup `--lookup-ngram 3`: essay +1.7%, Python +7.3%.
  - Across cards on the greedy essay: desktop 5090 1.19x (1.71 tokens a round), **PRO 4500 Blackwell
    1.07x (1.65), PRO 4500 Server 1.06x (1.68)**, 4090 1.15x. With host experts: 0.97–1.11x.
- **Round cost (derived from that table):** a DSpark round costs 1.54x (PRO 4500 WS) and 1.58x
  (Server) a plain step on GB203, against 1.44x on the desktop 5090. So **on our die DSpark breaks even
  at about 1.55 tokens a round, and each +0.1 token a round is worth about +6%.**
  - **GUESS for us:** greedy prose +5%, code +15–25%, T=1.0 prose 0.95–1.03x.
- **DSpark memory, the blocker for the 1M unit.** The drafter's 3 layers have the sliding pattern
  [True, False, True], so layer 1 is full attention. `spark_planned_bytes()` keeps F16 K/V for every
  position: 2 × 8 × 128 × 2 B = **4 KiB per token (4 GiB at 1M, 1.5 GiB at 384K)**. On top of that come
  the 0.39 GB of weights and the 103 MB Markov table. DSpark therefore only fits the smaller-context
  units.
- **Why T=1.0 hurts more than it has to:**
  - NInfer verifies DSpark with "coupled draws": the target samples with its keyed RNG and keeps a
    draft only while it equals that sample. Drafts are the drafter's argmax, so per-position
    acceptance = p_target(draft).
  - Leviathan/Chen rejection sampling with the drafter's distribution q accepts with probability
    1 − TV(p, q), which is much higher when both are spread (e.g. p = q = two-way 50/50: 0.5 vs 1.0).
  - NInfer's `--gumbel-sampling` couples MTP and assistant drafts through shared Gumbel noise. At
    T=1.0 it raised acceptance 0.443 → 0.485 (Gemma 4 assistant) and 0.362 → 0.403 (Flash-Next MTP;
    cli.md table). The docs say plainly that "DSpark and lookup drafts … stay greedy".
  - For EAGLE-3 on Llama-3.1-8B with proper rejection sampling, the speedup falls about 25% from
    T=0 to T=1 (3.94x → 2.95x, FastEagle table); acceptance length −10% (LK-losses table).
  - The vLLM Inkling recipe uses `"draft_sample_method":"probabilistic"`.
  - **Code idea for daytime:** Gumbel-coupled DSpark drafts (the draft = argmax(drafter logits + the
    target's keyed noise)). **GUESS:** +5–10% acceptance at T=1.0.
- **MoE verification cost:**
  - Each extra verified row routes 8 more experts. With independent routing, 4 rows would touch about
    29 distinct experts of 128 instead of 8 (GUESS; real routes correlate, so fewer).
  - Cascade (arXiv 2506.20675) found that static draft lengths slow MoE serving by up to 1.5x. Its
    utility-driven K limits the slowdown to 5% and gives +7–14% throughput.
  - MoE-Spec (2602.16052) caps the verified experts.
  - Lan 2026 (2610.34440) models step time as bytes / bandwidth + fixed. In that model the best draft
    length is a staircase in the acceptance rate.
  - NInfer's adaptive width (1–3) plus floor is this kind of control already.
- **Draft head pruning (FR-Spec, ACL 2025):** drafting over a frequency-ranked vocabulary subset cut
  LM-head work by 75% and gave 1.12x over EAGLE-2, with verification unchanged. Here that would trim
  the 103 MB Markov table and the target-head pass of each round. **GUESS:** +2–4% on top of DSpark.
- **Model-free drafting for agents:**
  - SuffixDecoding (NeurIPS 2025): mean 5.3x on AgenticSQL and 2.5x on SWE-Bench over vanilla
    decoding; outperformed by EAGLE on Spec-Bench. Another paper (2512.20573) saw negligible gains on
    its workloads.
  - NInfer's suffix-like `--ngram-draft-tokens` (with its archive) is refused for Inkling
    (`inkling2_core.cpp` l.133–143). Only `--lookup-ngram` exists. It can run beside DSpark (DSpark
    drafts where no lookup matches), but its drafts are capped at 7.

## 3. RTX 5090 Laptop specifics (measured on our container unless linked)

- **Chip:** GB203, 10,496 CUDA cores (82 SMs), 24 GB GDDR7, 256-bit, 28 Gbps, 896 GB/s. NVIDIA rates
  the boost clock at **1,597–2,160 MHz** depending on TGP; the VBIOS max is 3,090 MHz (`nvidia-smi`).
  L2 is 64 MB per Notebookcheck (not confirmed by NVIDIA). Olares rates the One at a max TGP of 175 W
  (150 W + 25 W Dynamic Boost).
- **Power limits (`nvidia-smi -q -d POWER`):** current 174.95 W, **default 95.00 W**, max 175 W. If
  the limit ever falls back to the default (for example after a driver reload), expect a large drop.
  Check `power.limit` after reboots.
- **Snapshot at 21:22–21:23 UTC, the 1M unit busy with another job's long prompt** (rx PCIe 4–7 GB/s,
  SM 100%, so prefill-like load, not decode):
  - P0, SM 2,107–2,235 MHz, memory **14,001 MHz = max** (no P2 downclock of GDDR7 under CUDA).
  - 148–160 W, 83–90 °C, target 87 °C, `clocks_event_reasons.active = 0x20` (**SW Thermal Slowdown**).
  - Since boot (23 h): SW power capping 943 s, SW thermal 67 s, HW thermal 0, HW power brake 0.
  - So both soft limiters engage on this box; the memory clock does not drop.
  - **Decode itself was not measured** (the GPU was busy). **GUESS:** memory-bound decode draws less
    (110–140 W) and is limited by thermals more than by the power cap, especially after a prefill has
    heated the chassis. The +11.7% between the 165 W and 200 W PRO 4500s suggests clocks are worth
    5–12% of decode here.
- **Telling power from thermal limits:** yes, `nvidia-smi` separates them.
  - Bits: `clocks_event_reasons.sw_power_cap` (0x4), `.sw_thermal_slowdown` (0x20),
    `.hw_thermal_slowdown`, `.hw_power_brake_slowdown` (`--help-query-gpu`; the old names
    `clocks_throttle_reasons.*` still work).
  - Cumulative microsecond counters `clocks_event_reasons_counters.{sw_power_cap,sw_thermal_slowdown,
    hw_thermal_slowdown,hw_power_brake_slowdown}`: read them before and after a run for exact shares.
  - `nvidia-smi dmon -s pucvt` gives power, temperature, clocks, pviol/tviol and PCIe.
    `Memory Current Temp` reads N/A on this part.
- **Clock control:**
  - `--gpu-clock-floor MHZ` (NInfer; NVML locked clocks) needs root on the GPU's host. Inside an LXC
    it usually fails gracefully (cli.md).
  - `nvidia-smi -lgc A,B` / `-rgc` on the Proxmox the host locks or resets the SM clock. This is a
    system setting, so it needs the owner's OK, and `-rgc` afterwards.

## 4. Ranked experiments for tonight (GPU free; serving unit stopped)

Common setup:

```
E=/opt/inkling/engine/ninfer-all-395ce8b-far3; A4=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
AQ=/opt/models/inkling/ninfer/Inkling-2-Mini-UD-Q4_K_XL-ninfer-v3.ninfer; export HOME=/root
```

### 1. Measure first: clocks during decode plus one nsys decode profile (30 min, no code)

```
nvidia-smi --query-gpu=clocks_event_reasons_counters.sw_power_cap,clocks_event_reasons_counters.sw_thermal_slowdown --format=csv   # before/after
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 250 > clk.csv &
NINFER_INKLING_KV_Q8=1 $E/ninfer_bench --weights $A4 -n 512 -r 5 --warmup 1 --max-ctx 12288      # cold, then after a 10-min prefill soak
nsys profile -f true -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi -o tg \
  $E/ninfer_bench --weights $A4 -n 64 -r 1 --warmup 1 --profile-measured --max-ctx 12288
nsys stats -f csv -r cuda_gpu_kern_sum tg.nsys-rep
```

- **Report:**
  - Kernels per token (Σ instances / 64; expect ~1,400).
  - GPU-busy time per token vs 8.17 ms (the gap share).
  - Achieved GB/s per kernel class (expert, attention, head GEMVs).
  - SM clock and limiter during decode.
- Add `NINFER_INKLING_DECODE_SPLITS=20` vs `128` at tg128 (expect ≤2%).
- **Optional, with the owner's OK:** `nvidia-smi -lgc` 1800/2100/2400/2700 on the host gives tok/s vs
  clock, which sizes the latency share. If decode is thermally throttled, chassis or fan settings are
  worth 5–12% (GUESS).

### 2. DSpark and lookup sweep on our traffic (flags only)

- **Context limit:** DSpark needs 4 KiB per token for its full layer, so test it at ≤384K (IQ4_XS
  device unit), not on the 1M unit.
- **Servers** on :8090:
  - `--spec none` (baseline)
  - the default: no `--spec`, which gives DSpark with 3 drafts adapting and floor 0.5
  - `--spec dspark --adaptive-mtp --draft-tokens 2`
  - `--draft-min-p 0.7`
  - default + `--lookup-ngram 3`
- **Load:** `gbench.py` CHAT (10 prompts, t=0 and t=1) plus `agentreplay.py --steps 8`.
- **Record:** tok/s and tokens a round (the server's speculation record).
- **Expected:** greedy prose +5%, code and tool JSON +15–25%, sampled prose about 0–5%. Keep a config
  only if the agent replay gains.

### 3. Expert residency on the 1M setup (no code)

- `$AQ` with `--expert-residency device --max-context` at the largest value that fits (~350–380K with
  `NINFER_INKLING_KV_Q8=1`; GUESS, check with `fit_ninfer.sh`), against the 1M unit, `ninfer_bench`
  tg128.
- **Expected:** 112 → ~117–119 tok/s (+5%), because it removes the per-visit host mailbox wait.
- If that holds, the daytime patch is to skip `ExpertDelivery` (single-stage compute, own graph key)
  while the elastic cache holds all 128 experts of every layer. That gets the same +5% and keeps 1M.

### 4. Attention requantization to Q6_K (no engine code; 1–2 h)

- Rewrite the GGUF so that only `attn_{q,gate,output,k,v,rel}` go from Q8_0 to Q6_K. Use the Unsloth
  fork's `llama-quantize --allow-requantize --tensor-type ...`, or a gguf-py copy that leaves every
  other tensor byte-identical (verify the NVFP4 expert hashes).
- Optionally also take the head to Q6_K on Q4_K_XL.
- Convert with `python -m tools.convert ... --recipe inkling2_gguf` (about 25 s).
- **Quality gate:** `ninfer-perplexity` KLD against the current artifact, within 0.009.
- **Expected:** −0.31 GB per token, +4–5% decode (+1.5% more from the head).

### 5. PDL patch (code; full rebuild with `-DNINFER_PDL=ON`; evening plus night)

- Launch the Inkling decode kernels and the GGUF `vector`/`moe` kernels via
  `ninfer::pdl::launch_consumer`.
- Use `pdl::enter()` in the small kernels. In the GEMVs, use `enter_streaming()` after the first
  weight loads and trigger after the main loop.
- Fold the per-visit `cudaMemsetAsync` into the route kernel; memset nodes break programmatic edges.
- **Check:** greedy 384-token text byte-identical, `ninfer_inkling2_kernels_test`, tg128.
- **Expected:** +5–15% (llama.cpp: +13–22% on small-active MoE, PRO 6000).
- Follow with concurrent Q/K/V graph branches (+2–5%, GUESS).

### 6. Later, not tonight

- Gumbel-coupled DSpark drafts for T=1.0.
- FR-Spec-style pruned draft head.
- A port of the fused MoE decode (prep/up/down) for SiTU.
- BF16 controllers.

## 5. Sources

- NInfer-all at 395ce8b85627, read on our container `/opt/src/ninfer-all`:
  - [docs/inkling2.md](https://github.com/iamwavecut/ninfer-all/blob/395ce8b85627/docs/inkling2.md)
    (what runs, cross-card table, DSpark, lookup, expert residency)
  - [docs/cli.md](https://github.com/iamwavecut/ninfer-all/blob/395ce8b85627/docs/cli.md)
    (`--spec`, `--draft-min-p`, `--adaptive-mtp`, `--lookup-ngram`, `--gumbel-sampling` table,
    `--gpu-clock-floor`)
  - [docs/performance.md](https://github.com/iamwavecut/ninfer-all/blob/395ce8b85627/docs/performance.md)
  - `src/models/inkling2/{executor.cpp,kernels.cu}`, `src/runtime/engine/inkling2_core.cpp`,
    `src/core/{pdl.cuh,expert_delivery.cu,cuda_host_handshake.cu}`,
    `src/ops/linear/gguf/{ggml_bridge.cu,ggml_bridge_vec.cuh}`, `CMakeLists.txt` l.97–151
- Our data:
  - `results-raw/ninfer/ninfer.txt` (tg128 122.37 ± 0.03; pp10000+tg128 108.85)
  - `documentation-README.md` (112 / 121 tok/s units)
  - `research/engines.md` §3–4 (vLLM GB200 3.85 ms step, SGLang B300 c=1, TokenSpeed monokernel, the
    SGLang cookbook quote)
  - GGUF headers via `bench/gguf_tok.py`
  - live `nvidia-smi` on our container, 21:22 UTC
- llama.cpp:
  - PDL [PR #22522](https://github.com/ggml-org/llama.cpp/pull/22522)
  - TG fusion/streams [discussion #17621](https://github.com/ggml-org/llama.cpp/discussions/17621)
  - top-k MoE fusion #16130
- CUDA:
  - [Programmatic Dependent Launch (CUDA 13.2 guide §4.5)](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
  - [CUTLASS dependent kernel launches](https://docs.nvidia.com/cutlass/media/docs/cpp/dependent_kernel_launch.html)
  - [NVML clocks event reasons](https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html)
- Megakernels:
  - [Hazy Research, Look Ma, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
  - [MPK, arXiv 2512.22219 / OSDI '26](https://arxiv.org/abs/2512.22219)
- Speculative decoding:
  - [FR-Spec 2502.14856](https://arxiv.org/abs/2502.14856)
  - [SuffixDecoding 2411.04975](https://arxiv.org/abs/2411.04975)
  - [2512.20573](https://arxiv.org/pdf/2512.20573)
  - [Cascade 2506.20675](https://arxiv.org/abs/2506.20675)
  - [MoE-Spec 2602.16052](https://arxiv.org/abs/2602.16052)
  - [Lan, MoE spec draft length 2610.34440](https://arxiv.org/abs/2610.34440)
  - [EAGLE-3 2503.01840](https://arxiv.org/abs/2503.01840)
  - [FastEagle 2509.20416](https://arxiv.org/pdf/2509.20416)
  - [LK losses 2602.23881](https://arxiv.org/pdf/2602.23881)
- Hardware:
  - [NVIDIA RTX 50 laptops (boost 1,597–2,160 MHz)](https://www.nvidia.com/en-eu/geforce/laptops/50-series/)
  - [Notebookcheck RTX 5090 Laptop (L2 64 MB)](https://www.notebookcheck.com/Nvidia-GeForce-RTX-5090-Laptop-Grafikkarte-Benchmarks-und-Spezifikationen.941441.0.html)
  - [Olares One (max TGP 175 W)](https://one.olares.com/)
  - [RTX PRO 4500 Blackwell](https://www.nvidia.com/rtx-pro-4500) and
    [Server Edition, 165 W](https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/);
    [Puget, 200 W, 896 GB/s, 10,496 cores](https://www.pugetsystems.com/parts/Video-Card/NVIDIA-RTX-PRO-4500-Blackwell-32GB-PCI-E-16224/)
