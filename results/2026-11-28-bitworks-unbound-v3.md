# 2026-11-28, BitWorks cluster (CT227): Unbound v3 on NInfer-all 2026-11-27.5

Measurements from the BitWorks Proxmox cluster, CT227, same GPU as this repo's
runs: RTX 5090 Laptop GPU (GB203, 24 GB), one request at a time, 28 Nov 2026.

## Setup

- Model: `nokeepai/Inkling-2-Mini-Unbound-v3-Q4_K_M.gguf` (17,782,517,280 bytes,
  sha256 62a9b083b6a2ed71576b8d3c7969e7fe980900a3d1cf12058adba69fbb878977),
  converted without requantizing to
  `Inkling-2-Mini-Unbound-v3-Q4_K_M-ninfer-v3.ninfer` (18,646,497,536 bytes).
- Engine: NInfer-all **2026-11-27.5** (`ninfer-all-20261127-4a714474`), newer than
  the 2026-11-21.2 this repo pins.
- Serving unit (`inkling2-mini-ninfer-1m.service`):
  `--max-context 786432 --spec dspark --expert-residency host --vision
  --vision-residency overlay --reasoning-loop conclude --host-kv-mib 20480`,
  env `NINFER_INKLING_KV_Q8=1`, `NINFER_INKLING_DECODE_SPLITS=128`,
  host 0.0.0.0 port 8080. Model id `inkling2-mini`.
- DSpark is **on** here (`--spec dspark`), unlike this repo's served unit.

## Speed (live endpoint, /v1/chat/completions, temperature 0)

| Prompt | Prefill | Decode | DSpark accepted / drafted |
|---|---:|---:|---:|
| 1,944 tok | 3,849 tok/s | 111.9 tok/s | 81/312 |
| 9,624 tok | 10,580 tok/s | 110.7 tok/s | 68/252 |
| 26,904 tok | 5,022 tok/s | 106.6 tok/s | 102/364 |
| 120,024 tok | 3,567 tok/s | 74.8 tok/s | 80/325 |

Short-chat smoke test peaked at 165.4 tok/s decode. Context window 786,432 tokens.

## Comparison with this repo's numbers (2026-11-21.2, IQ4_XS, 4-bit KV, DSpark off)

- Prefill 2K / 10K: repo measured 3,223 / 2,907 tok/s; we measure 3,849 / 10,580.
- Decode short chat: repo 121 tok/s; we measure 110–112 tok/s steady, 165 peak
  with DSpark on.
- Decode at ~124K context: repo 78 tok/s; we measure 74.8 tok/s at 120K.

Differences: newer engine build, Unbound-v3 Q4_K_M weights instead of
UD-IQ4_XS, q8_0 KV instead of q4_0, DSpark enabled.

## Notes

- The repo's finding that DSpark "doesn't pay" was measured on 2026-11-21.2 at
  temperature 1.0; on 2026-11-27.5 with `--spec dspark` we see ~25–30% draft
  acceptance and a short-chat decode peak of 165 tok/s vs ~112 without drafting
  on the same build earlier the same day (Strata GGUF path, no drafter: 76 tps).
- Raw bench script: repeated `max_tokens=128/256` chat completions with a
  repeated-sentence prompt, timings from the response `timings` field.
