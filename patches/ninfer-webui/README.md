# Web panel compatibility

A patch for a NInfer web panel (a Node.js chat and monitor UI written for NInferno's API) at its 0.1.0 release. NInfer-all reports a model's image support and its runtime metrics in other formats:

- **Images:** read from `modalities.vision` or `architecture.input_modalities` when `capabilities.images` is missing.
- **Metrics:** a third adapter, `ninferall`, beside the NInferno and vLLM ones. It reads `llamacpp:requests_processing`, `llamacpp:requests_deferred`, the prompt and generation counters and seconds, and `ninfer:reused_prompt_tokens_total` and `ninfer:draft_*`. Per-request sums that NInfer-all doesn't export stay unavailable instead of zero.
