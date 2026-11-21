# Changelog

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
