# Changelog

## 2026-11-21

- **Serving setup:** NInfer-all 2026-11-21.2 plus [the patch](patches/ninfer-all), with UD-IQ4_XS, 4-bit KV, 736K context, images on and 128 decode splits ([`config/systemd/inkling2-mini-ninfer.service`](config/systemd/inkling2-mini-ninfer.service)).
- **NInfer-all patch:**
  - 8- and 4-bit KV for the full-attention visits; the 4-bit one with a Walsh-Hadamard rotation.
  - Tensor-core attention for a prompt chunk's far keys.
  - Decode split override.
- **1M on NInfer-all with experts in host memory** (experimental: exact at 387K, failed its one test at 968K).
- **llama.cpp profiles:** 256K, 512K and 1M on Unsloth's mix rebuilt from git with #385/#386 and five patches of ours (from the night of 20–21 Nov).
- **Web panel patch:** NInfer-all compatibility, for image support and metrics.
- **Tools:** speed, fit, KLD, perplexity, retrieval, image and quality tests, with their results.
