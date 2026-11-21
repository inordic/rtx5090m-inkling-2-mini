# NInfer-all patch

Two commits on NInfer-all release `2026-11-21.2` (`395ce8b85627`), touching only `src/models/inkling2/` (`kernels.h`, `kernels.cu`, `executor.cpp`). Apply both, in order, with `git am`. [RECIPE.md](../../RECIPE.md#3-ninfer-all-with-the-patches) lists the environment variables that switch each part.

- **8- and 4-bit KV for the full-attention visits.** q8_0 or q4_0 slots (136 / 72 bytes against 256). `kv_post` quantizes a warp's 32 values per block, and the attention kernel dequantizes while it fills its F16 shared-memory tile. The 4-bit cache adds a normalized 128-point Walsh-Hadamard rotation:
  - of K (after its clip) and V, when they are written;
  - of each query, inside the attention kernel;
  - of the weighted sum, back again, before the gate and the split partials.

  The model has no RoPE, so q·k is unchanged by the rotation.
- **Far keys on tensor cores.** For a prompt chunk of a full visit, keys before `first - extent` (extent = 1,024, the relative-bias table) are plain dot-product attention, and every one is visible.
  - `far_attention_kernel` handles them: 32 chunk rows × 3 query heads per CTA, 6 warps of 16 rows, 64-key tiles, `mma.sync.m16n8k16` F16 with FP32 accumulators, `ldmatrix.trans` for V and an exp2 online softmax.
  - It writes split 0 of the executor's existing partial layout `(acc, m, l)`.
  - The original kernel, starting at `key_begin = far_end`, writes split 1.
  - `attention_combine_kernel` merges them with the sink and the gate.
- **Decode splits.** `NINFER_INKLING_DECODE_SPLITS` overrides the full visits' decode key splits (default 2 × SMs / KV heads).
- **0002: P out of the F16 subnormal range.** The far kernel computed P = exp2(s − m) and rounded it to F16 for P·V. In diffuse heads many keys sit more than about 14 (log2) below the row maximum. Their P became F16 subnormals or zero in the product while the FP32 row sum still counted them, so the output lost mass in proportion to the number of far keys. It now computes P = exp2(s − m + 15), at most 2¹⁵, and reports m − 15 for the split, so acc and l carry the same factor and the combine is unchanged. Retrieval at 694K and 968K went from drifting into the document to exact.
