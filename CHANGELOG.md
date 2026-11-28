# Changelog

## 2026-11-28, README restructured + status update

- README rewritten into a structured overview (what we run / performance / quality / models / findings / layout / caveats); all original measurements unchanged.
- Status corrections verified against upstream on 2026-11-28: vLLM [#69028](https://github.com/vllm-project/vllm/pull/69028) and SGLang [#51926](https://github.com/sgl-project/sglang/pull/51926) are **merged** (2026-11-21 / 2026-11-26); NInfer-all has newer releases (2026-11-27.x, 2026-11-28.3 at `4d266023`); Unsloth's GGUF repo moved to `8078d149` (2026-11-23) with a UD-Q4_K_M variant and `Mainline_Support/`.
- DSpark finding updated: on NInfer-all 2026-11-27.5 with `--spec dspark`, 25–30% draft acceptance and a 165 tok/s short-chat decode peak vs 112 without (see [results/2026-11-28-bitworks-unbound-v3.md](results/2026-11-28-bitworks-unbound-v3.md)).

## 2026-11-28, BitWorks cluster update (CT227, Unbound v3)

- New engine build **NInfer-all 2026-11-27.5** with **DSpark on** (`--spec dspark`),
  serving `nokeepai/Inkling-2-Mini-Unbound-v3-Q4_K_M` at 786K context, q8_0 KV,
  experts in host RAM. Measured on the same RTX 5090 Laptop GPU:
  prefill 3,849 / 10,580 / 3,567 tok/s at 2K / 10K / 120K prompts; decode
  110–112 tok/s short context (165 peak), 74.8 at 120K. DSpark acceptance
  25–30%. Details and raw numbers:
  [results/2026-11-28-bitworks-unbound-v3.md](results/2026-11-28-bitworks-unbound-v3.md).

## 2026-11-22, night run

- **A 20 GiB host cache in the 1M unit** (`--host-kv-mib 20480`). A follow-up on a long document after another chat now resumes, for documents up to about 600K: 236K resumed in 2.6 s instead of 141 s. Before, everything over about 230K was read again.
- **Measured, not adopted:**
  - DSpark: +34% on code, but −11 to −13% on Swedish.
  - Two 512K slots: they don't help clients that drop their reasoning.
  - A tensor-core decode kernel: slower; decode at depth is close to the memory floor.
- **Swedish by reasoning effort:** low ranked best in a blind test (12 of 24 trios best; mean rank 1.79 against 2.00 for high) and is about 40% faster. Recommended as the default; not applied.
- **Report:** [research/2026-11-22-night-run.md](research/2026-11-22-night-run.md), with six research notes in [research/2026-11-21-night2/](research/2026-11-21-night2/).

## 2026-11-21, late evening

- **Quality first:** the 1M unit now serves UD-Q4_K_XL with an 8-bit KV cache, instead of UD-IQ4_XS with 4-bit. NLL −0.11% at a 196K window and −0.09% at 32K. 6/6 on decoy and two-step retrieval at 200K and 500K. Exact at 387K and 968K. 2–4% slower on short chats and long prompts, and 7–21% slower decoding deep in the context.
- The 4-bit cache's NLL cost grows with the window (+0.05% at 32K, +0.09% at 196K); the 8-bit one stays at rounding level.
- `scripts/03-convert.sh` takes `WEIGHTS`, and `01-download.sh` fetches both weight files.

## 2026-11-21, evening

- **RECIPE.md** (replaces BUILD.md): the full setup, from the LXC container and GPU passthrough to the served model and the web panel ([`scripts/05-panel.sh`](scripts/05-panel.sh), [`config/ninfer-ui/`](config/ninfer-ui)). `scripts/04-serve.sh` starts the 1M profile by default.
- **NInfer-all patch 0002: keep P out of the F16 subnormal range** in the tensor-core far-key kernel. Before it, retrieval failed past about 400K tokens: at 694K and 968K the thinking drifted into the document. After it, 694K and 968K answer exactly.
- **1M on NInfer-all is no longer experimental:** 968K tokens read in 20 min, decoded at 24 tok/s, the fact exact.

## 2026-11-21

- **Serving setup:** NInfer-all 2026-11-21.2 plus [the patch](patches/ninfer-all), with UD-IQ4_XS, 4-bit KV, 736K context, images on and 128 decode splits ([`config/systemd/inkling2-mini-ninfer.service`](config/systemd/inkling2-mini-ninfer.service)).
- **NInfer-all patch:**
  - 8- and 4-bit KV for the full-attention visits; the 4-bit one with a Walsh-Hadamard rotation.
  - Tensor-core attention for a prompt chunk's far keys.
  - Decode split override.
- **1M on NInfer-all with experts in host memory.**
- **llama.cpp profiles:** 256K, 512K and 1M on Unsloth's mix rebuilt from git with #385/#386 and five patches of ours (from the night of 20–21 Nov).
- **Web panel patch:** NInfer-all compatibility, for image support and metrics.
- **Tools:** speed, fit, KLD, perplexity, retrieval, image and quality tests, with their results.
