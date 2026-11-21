# Build and serve

The setup this repo measures: Ubuntu 24.04 in an LXC container with the host's NVIDIA driver (595.58, CUDA 13.2) passed in, 8 cores, 48 GB RAM and about 60 GB of disk for one model. Every input is pinned:

| Input | Pin |
|---|---|
| NInfer-all | release `2026-11-21.2`, commit `395ce8b85627bcb2d53a1a81623088eab755443c` |
| Unsloth GGUFs | `unsloth/Inkling-2-Mini-GGUF` at `7debc574b39833224c0a95f1a7b33858efcf3434` |
| Release config and tokenizer | `thinkingmachines/Inkling-2-Mini` at `1fb4134b9a74f9681054f4ef82e4bf1f458a2337` |
| CUDA toolkit | 13.2.2 (nvcc 13.2.86). Not 13.2.0 or 13.2.1: their `cicc` miscompiles ggml's IQ1_S/IQ2_S/IQ3_S kernels for `sm_120a` |
| llama.cpp (optional) | upstream tag `b12572` plus the PRs in [`patches/llama.cpp/mix2-prs.txt`](patches/llama.cpp/mix2-prs.txt) |

Run the scripts as root from the repository root.

## 1. System

```bash
scripts/00-system.sh
```

This installs the build tools and the CUDA 13.2 toolkit (not the driver) and creates a venv with the `hf` CLI in `/opt/venv-hf`.

## 2. Model files

```bash
scripts/01-download.sh                    # UD-IQ4_XS, vision projector, DSpark drafter, release config
LLAMA_PROFILES=1 scripts/01-download.sh   # also UD-Q4_K_XL and UD-IQ3_XXS for the llama.cpp profiles
```

## 3. NInfer-all with the patches

```bash
scripts/02-build-ninfer-all.sh
```

This clones NInfer-all, checks out the pinned release, applies [`patches/ninfer-all/*.patch`](patches/ninfer-all) (two commits) with `git am`, and builds the `120a` target with CUDA 13.2. It takes about 25 minutes on 8 cores. The binaries go to `/opt/inkling/engine/ninfer-all`.

The patches change only `src/models/inkling2/` (kernels and executor). Each new path is switched by an environment variable, and with none set the engine behaves as released:

| Variable | Effect |
|---|---|
| `NINFER_INKLING_KV_Q8=1` | The 8 full-attention visits keep K and V as q8_0 blocks: 136 bytes a slot, 17 KiB a token |
| `NINFER_INKLING_KV_Q4=1` | The same as q4_0 blocks: 72 bytes a slot, 9 KiB a token, with a Walsh-Hadamard rotation of K, V and Q |
| `NINFER_INKLING_KV_ROT=0` | Turns the rotation off (4-bit only; costs about twice the NLL) |
| `NINFER_INKLING_FAR=0` | Sends prompt chunks back through the original attention kernel instead of the tensor-core path for keys beyond the 1,024-position relative table |
| `NINFER_INKLING_DECODE_SPLITS=N` | Key ranges of a decode step's full-visit attention, 1–128. The default is 2 × SMs / KV heads (20 on an 82-SM card); we use 128 |

The sliding-window rings, their checkpoints, the prompt staging rings and the DSpark drafter's caches stay F16. Prefix images and the growing KV regions of `--expert-residency host` account for the smaller slots.

## 4. The NInfer artifact

```bash
scripts/03-convert.sh
```

NInfer's converter reads the weights from the GGUFs and the tokenizer, chat template and config from the release. It imports every matrix row for row, without requantizing:
- **Experts:** NVFP4 in 20 of the 24 layers (Thinking Machines' own); Q5_K, Q4_K or IQ4_XS gate/up and Q5_0 or IQ4_NL down in the other 4.
- **Attention:** Q8_0, with Q6_K or Q5_K in 7 layers.
- **Embeddings and head:** Q8_0 embeddings, Q6_K head.
- **Small parts:** FP32.
- **Also included:** the vision tower and the DSpark drafter.

The result is one file of 16,790,806,016 bytes in `/opt/models/inkling/ninfer/`, the same size NInfer-all's documentation lists. It takes about 2 minutes.

## 5. Serve

```bash
scripts/04-serve.sh
```

This installs and starts [`config/systemd/inkling2-mini-ninfer.service`](config/systemd/inkling2-mini-ninfer.service):

```
NINFER_INKLING_KV_Q4=1 NINFER_INKLING_DECODE_SPLITS=128 \
ninfer-serve Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --model-id inkling2-mini \
  --max-context 753664 --spec none --vision --vision-residency overlay \
  --reasoning-loop conclude --host 0.0.0.0 --port 8080
```

- **Context:** 736K tokens. Without `--vision` the card holds 786K.
- **Vision overlay:** the vision tower lives in pinned host memory and borrows 156 MiB of the GPU only while it encodes an image.
- **Reasoning loops:** `--reasoning-loop conclude` checks the thinking every 512 tokens. When it repeats whole passages, the thinking is closed and the model answers.
- **First start:** NInfer calibrates its routes for the card, which takes 1–3 minutes, and keeps the profile under root's home. That is why the unit sets `HOME=/root`.
- **Memory:** the GPU holds about 23.6 of its 24.5 GB.
- **API:** OpenAI-compatible at `http://<host>:8080/v1`, with llama.cpp-style `timings` in responses and `llamacpp:*` / `ninfer:*` counters on `/metrics`. The model id is checked: send `"model": "inkling2-mini"`.
- **Reasoning effort:** the chat template sets it. Use `reasoning_effort` (`none` … `xhigh`) at the top level or in `chat_template_kwargs`. The default is `high`.

The other units are alternatives. Each one conflicts with the rest, so starting one stops the others:

| Unit | Engine | Context | Weights / KV | Notes |
|---|---|---|---|---|
| `inkling2-mini-ninfer.service` | NInfer-all + patch | 736K | IQ4_XS / 4-bit | images; the setup in the tables |
| `inkling2-mini-ninfer-1m.service` | NInfer-all + patches | 1M | IQ4_XS / 4-bit, experts in host RAM | exact at 968K: 20 min to read, 24 tok/s; short chats 114 tok/s |
| `inkling2-mini-512k.service` | llama.cpp mix + 5 patches | 512K | Q4_K_XL / q4_0 | proven at 470K |
| `inkling2-mini-256k.service` | llama.cpp mix + 5 patches | 256K | Q4_K_XL / q8_0 | KV cost within noise |
| `inkling2-mini-1m.service` | llama.cpp mix + 5 patches | 1M | IQ3_XXS / q4_0 | proven at 968K (3/3), 37 min to read |

## 6. Optional: the llama.cpp profiles

```bash
scripts/11-build-llama-mix.sh
```

This rebuilds Unsloth's Inkling mix from git: upstream `b12572` plus 30 pinned PRs, the 28 of Unsloth's b12572 manifest in order plus their #385 and #386. Unsloth's `additive_merge.py` resolves the add/add conflicts. Then the script applies this repo's five patches:

1. `banded-qkv`: banded flash attention accepts quantized KV (q8_0, q5_1, q5_0, q4_1, q4_0).
2. `banded-qload`: the banded tensor-core kernel dequantizes q8_0/q4_0 tiles while loading them, so there is no F16 copy of a layer's KV. The output is bit-identical to the copy path.
3. `fattn-qvec`: standard flash attention on a large quantized cache uses the vector kernel for at most 32 rows, which avoids an F16 copy of the whole cache on short prompt tails.
4. `banded-noreserve`: the CUDA buffer type no longer reserves an F16 K+V copy for every banded node.
5. `banded-mask-once`: one view of the band mask per graph instead of a copy per layer. The 256K compute buffer drops from 2,394 to 377 MiB.

The binaries keep their build tree as RUNPATH, so the units set `LD_LIBRARY_PATH` to the install directory.

## 7. Optional: a web panel

[`patches/ninfer-webui/`](patches/ninfer-webui) is a small patch for a NInfer web panel built for NInferno's formats. It reads image support from NInfer-all's `modalities.vision` / `architecture.input_modalities`, and adds a metrics adapter for NInfer-all's `llamacpp:*` and `ninfer:*` counters.

## 8. Check it

```bash
cd bench
python3 vision_test.py --base http://127.0.0.1:8080          # three coloured squares
AT_MODEL=inkling2-mini python3 needle.py --port 8080 --cpt 3.55 --haystack hay.txt \
  --noun "catalog number" --effort low --lengths 131072 --depths 0.5 --label check --out needle.jsonl
quality/run_ninfer.sh 8080 mylabel                            # questions, Swedish set, agent loop
```

`make_hay.py` builds `hay.txt` from ten Project Gutenberg novels. `make_kld_corpus.py` builds the 131K-token evaluation text: English fiction, Swedish Wikipedia and code. The speed, fit, depth and split scripts take the engine directory as their first argument.
