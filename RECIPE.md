# Recipe: from an empty container to a served model

The complete setup we run, in order. It takes about an hour, most of it the NInfer-all build and the downloads. Every input is pinned:

| Input | Pin |
|---|---|
| NInfer-all | release `2026-11-21.2`, commit `395ce8b85627bcb2d53a1a81623088eab755443c` |
| Unsloth GGUFs | `unsloth/Inkling-2-Mini-GGUF` at `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`. We downloaded from `7debc574`, which Unsloth's history squash removed on 21 Nov (00:46 UTC); the files we use have the same SHA-256 at `ae9327c5` |
| Release config and tokenizer | `thinkingmachines/Inkling-2-Mini` at `1fb4134b9a74f9681054f4ef82e4bf1f458a2337` |
| CUDA toolkit | 13.2.2 (nvcc 13.2.86). Not 13.2.0 or 13.2.1: their `cicc` miscompiles ggml's IQ1_S/IQ2_S/IQ3_S kernels for `sm_120a` |
| llama.cpp (optional) | upstream tag `b12572` plus the PRs in [`patches/llama.cpp/mix2-prs.txt`](patches/llama.cpp/mix2-prs.txt) |

Run the scripts as root, from the repository root, inside the container.

**What runs at the end:** `inkling2-mini-ninfer-1m.service`. That is NInfer-all with this repo's two patches, the UD-Q4_K_XL weights, an 8-bit KV cache, 1M context with the experts in host RAM, images on, and the reasoning-loop guard, serving an OpenAI-compatible API on port 8080. Optionally, the web panel on 8081/8443.

## 0. The container

We use an unprivileged LXC container on Proxmox VE: Ubuntu 24.04, 8 cores, **48 GB RAM** (the 1M profile pins 13 GB of experts plus up to 8 GB of prefix images), and about 60 GB of disk (120 GB with the llama.cpp profiles' GGUFs). Turn nesting on if you want the web panel: its systemd sandbox needs it.

The NVIDIA driver is installed on the host only (595.58 here; CUDA 13.2 or newer is required). The container gets the device nodes and the driver's user-space libraries bind-mounted. In `/etc/pve/lxc/<id>.conf` on the host:

```
lxc.cgroup2.devices.allow: c 195:* rwm
lxc.cgroup2.devices.allow: c 507:* rwm
lxc.cgroup2.devices.allow: c 511:* rwm
lxc.mount.entry: /dev/nvidia0 dev/nvidia0 none bind,optional,create=file
lxc.mount.entry: /dev/nvidiactl dev/nvidiactl none bind,optional,create=file
lxc.mount.entry: /dev/nvidia-uvm dev/nvidia-uvm none bind,optional,create=file
lxc.mount.entry: /dev/nvidia-uvm-tools dev/nvidia-uvm-tools none bind,optional,create=file
lxc.mount.entry: /dev/nvidia-caps dev/nvidia-caps none bind,optional,create=dir
lxc.mount.entry: /usr/lib/x86_64-linux-gnu/libcuda.so.595.58.03 usr/lib/x86_64-linux-gnu/libcuda.so.1 none bind,ro,optional,create=file
lxc.mount.entry: /usr/lib/x86_64-linux-gnu/libcuda.so.595.58.03 usr/lib/x86_64-linux-gnu/libcuda.so none bind,ro,optional,create=file
lxc.mount.entry: /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.595.58.03 usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 none bind,ro,optional,create=file
lxc.mount.entry: /usr/lib/x86_64-linux-gnu/libnvidia-cfg.so.595.58.03 usr/lib/x86_64-linux-gnu/libnvidia-cfg.so.1 none bind,ro,optional,create=file
lxc.mount.entry: /usr/bin/nvidia-smi usr/bin/nvidia-smi none bind,ro,optional,create=file
```

- **Majors:** check yours with `ls -l /dev/nvidia*` on the host. 195 is the GPU and control device; the `nvidia-uvm` (507 here) and `nvidia-caps` (511 here) majors vary between systems.
- **Driver upgrades:** the library lines name the driver version. After a host driver upgrade, update them.
- **One engine per GPU:** the profiles use 19–23.7 GB of the 24 GB, so if other containers share the card, run one engine at a time.

Check inside the container: `nvidia-smi` lists the GPU with its driver version and memory.

## 1. System

```bash
scripts/00-system.sh
```

This installs the build tools and the CUDA 13.2 toolkit (not the driver) and creates a venv with the `hf` CLI in `/opt/venv-hf`.

## 2. Model files

```bash
scripts/01-download.sh                    # UD-Q4_K_XL and UD-IQ4_XS, vision projector, DSpark drafter, release config
LLAMA_PROFILES=1 scripts/01-download.sh   # also UD-IQ3_XXS for the llama.cpp 1M profile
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
scripts/03-convert.sh                     # UD-Q4_K_XL, for the 1M unit (18,686,810,112 bytes)
WEIGHTS=UD-IQ4_XS scripts/03-convert.sh   # UD-IQ4_XS, for the 736K unit
```

NInfer's converter reads the weights from the GGUFs and the tokenizer, chat template and config from the release. It imports every matrix row for row, without requantizing. For UD-IQ4_XS:
- **Experts:** NVFP4 in 20 of the 24 layers (Thinking Machines' own); Q5_K, Q4_K or IQ4_XS gate/up and Q5_0 or IQ4_NL down in the other 4.
- **Attention:** Q8_0, with Q6_K or Q5_K in 7 layers.
- **Embeddings and head:** Q8_0 embeddings, Q6_K head.
- **Small parts:** FP32.
- **Also included:** the vision tower and the DSpark drafter.

The IQ4_XS result is 16,790,806,016 bytes, the same size NInfer-all's documentation lists. UD-Q4_K_XL keeps the same NVFP4 experts and has K-quants elsewhere. Each conversion takes about 2 minutes and writes one file to `/opt/models/inkling/ninfer/`.

## 5. Serve

```bash
scripts/04-serve.sh                      # 1M: inkling2-mini-ninfer-1m (what we run): Q4_K_XL, 8-bit KV
PROFILE=ninfer scripts/04-serve.sh       # 736K: IQ4_XS, 4-bit KV, experts on the GPU, the fastest
```

This installs all the units and starts one. The 1M unit, [`config/systemd/inkling2-mini-ninfer-1m.service`](config/systemd/inkling2-mini-ninfer-1m.service), runs:

```
HOME=/root NINFER_INKLING_KV_Q8=1 NINFER_INKLING_DECODE_SPLITS=128 \
ninfer-serve Inkling-2-Mini-UD-Q4_K_XL-ninfer-v3.ninfer --model-id inkling2-mini \
  --max-context 1048576 --spec none --expert-residency host \
  --vision --vision-residency overlay --reasoning-loop conclude --host-kv-mib 20480 --host 0.0.0.0 --port 8080
```

- **Experts in host RAM:** `--expert-residency host` pins the 13.1 GiB of routed experts in host memory. The GPU keeps an elastic cache of them: at short context it holds every expert, and as a conversation grows its KV takes the space and the least-used experts are dropped.
  - Short chats decode at 112 tok/s, against 121 for IQ4_XS with every expert on the GPU.
  - A 968K-token document reads in 21 minutes and decodes at 19 tok/s.
- **A 20 GiB host cache for conversations** (`--host-kv-mib 20480`; the default is 8 GiB):
  - There is one conversation slot. When another chat takes it, the finished conversation is kept as an image in pinned host RAM, and resumes from there.
  - At 17 KiB a token, the default 8 GiB holds a conversation of about 230K tokens at most. Past that, a follow-up after another chat reads the whole document again: 141 s at 236K, 21 min at 1M.
  - With 20 GiB, a 236K follow-up after another chat reused 235,811 tokens and answered in 2.6 s.
  - A finished conversation is stored twice: where the question ended and where the answer ended. So 20 GiB covers documents up to about 600K. At 618K the follow-up read everything again (592 s).
  - RAM: 15 GB of pinned experts plus 20 GB of host cache, out of 48 GB.
- **The 8-bit cache:** 17 KiB a token, up to 17.9 GB at 1M, growing as the conversation does. It costs nothing measurable in quality; 4-bit costs +0.09% NLL at 196K windows.
- **Context:** 1M tokens. The 736K unit (`inkling2-mini-ninfer.service`, `--max-context 753664`, experts on the GPU) holds 786K without `--vision`.
- **Vision overlay:** the vision tower lives in pinned host memory and borrows 156 MiB of the GPU only while it encodes an image.
- **Reasoning loops:** `--reasoning-loop conclude` checks the thinking every 512 tokens for repeated passages. Inkling has no way to close its thinking early, so for this model the guard stops the reply: `finish_reason` is `length` and there is no answer text. That happens after about 2,560 thinking tokens (24 s) instead of at the request's limit. We saw it on 3 of 207 test answers, all on the same question about a made-up Python function.
- **First start:** NInfer calibrates its routes for the card, which takes 1–3 minutes, and keeps the profile under root's home. That is why the unit sets `HOME=/root`.
- **Memory:** the GPU holds 19–23.7 of its 24.5 GB, depending on the profile and how far the KV has grown.
- **API:** OpenAI-compatible at `http://<host>:8080/v1`, with llama.cpp-style `timings` in responses and `llamacpp:*` / `ninfer:*` counters on `/metrics`. The model id is checked: send `"model": "inkling2-mini"`.
- **Reasoning effort:** the chat template sets it. Use `reasoning_effort` (`none` … `xhigh`) at the top level or in `chat_template_kwargs`. The default is `high`.

The other units are alternatives. Each one conflicts with the rest, so starting one stops the others:

| Unit | Engine | Context | Weights / KV | Notes |
|---|---|---|---|---|
| **`inkling2-mini-ninfer-1m.service`** | NInfer-all + patches | 1M | Q4_K_XL / 8-bit, experts in host RAM | **what we run.** Images; exact at 968K (21 min to read, 19 tok/s) and on decoys and two-step lookups at 500K; short chats 112 tok/s |
| `inkling2-mini-ninfer.service` | NInfer-all + patches | 736K | IQ4_XS / 4-bit | images; short chats 121 tok/s; exact at 694K |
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

## 7. Optional: the web panel

We run a NInfer web UI beside the engine: a Node.js chat and monitor panel written for NInferno's API (release 0.1.0; its source is not part of this repo). [`patches/ninfer-webui/`](patches/ninfer-webui) makes it work with NInfer-all: it reads image support from `modalities.vision` / `architecture.input_modalities`, and adds a metrics adapter for the `llamacpp:*` and `ninfer:*` counters.

```bash
PANEL_SRC=/path/to/ninfer-webui PANEL_REV=<the 0.1.0 commit> PANEL_IP=<container address> scripts/05-panel.sh
```

The script does five things:
1. It installs Node v22.23.3 (the official tarball, checked against its SHA-256) under `/opt/ninfer-ui/runtime`.
2. It exports the panel at the given commit to `/opt/ninfer-ui/app` and applies the patch.
3. It installs [`config/ninfer-ui/`](config/ninfer-ui): the unit, `accounts.conf` (accounts, HTTPS, listen on 0.0.0.0) and `monitoring.conf` (GPU readings through `nvidia-smi`).
4. It makes a self-signed certificate.
5. It enables the service.

Then:
- `http://<host>:8081` is the monitor, with no sign-in. It shows activity and speeds, never prompts.
- `https://<host>:8443` is sign-in and chat. The first admin password is in `/var/lib/private/ninfer-ui/initial-admin-password`, and must be changed at the first sign-in.
- **Updates through the panel's own updater replace the app,** so re-apply the patch afterwards.

## 8. Check it

```bash
cd bench
python3 vision_test.py --base http://127.0.0.1:8080          # three coloured squares
AT_MODEL=inkling2-mini python3 needle.py --port 8080 --cpt 3.55 --haystack hay.txt \
  --noun "catalog number" --effort low --lengths 131072 --depths 0.5 --label check --out needle.jsonl
quality/run_ninfer.sh 8080 mylabel                            # questions, Swedish set, agent loop
```

Use "catalog number" as the planted noun: Inkling sometimes refuses to read out an "access code" as a credential. `make_hay.py` builds `hay.txt` from ten Project Gutenberg novels. `make_kld_corpus.py` builds the 131K-token evaluation text: English fiction, Swedish Wikipedia and code. The speed, fit, depth and split scripts take the engine directory as their first argument.

## 9. Start at boot, switch profiles

- **Start at boot:** `systemctl enable inkling2-mini-ninfer-1m`. Enable only one engine unit.
- **Switch profiles:** `systemctl start <other unit>`. The units conflict with each other, so starting one stops the running one.
- **Give the GPU to something else:** `systemctl stop inkling2-mini-ninfer-1m`.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "KV caches … need … MiB" or "workspace … need more than … free" at startup | Not enough free GPU memory: another process holds the GPU (check `nvidia-smi` on the host), or the context is set too large for the profile |
| Every start calibrates for 1–3 minutes | The unit's `HOME` isn't `/root`, so NInfer can't find `~/.cache/ninfer/device-profiles.json` |
| HTTP 404 on chat | The model id is checked: send `"model": "inkling2-mini"` |
| The reply is a long thought with no answer | A reasoning loop. Keep `--reasoning-loop conclude`, and set `max_tokens` for agents |
| Long-document answers drift into the document's text | An engine without patch 0002 (F16 underflow in the far-key kernel). Rebuild with both patches |
| A llama.cpp unit loads the wrong libraries | Its binaries carry their build tree as RUNPATH; the units set `LD_LIBRARY_PATH` |
| `nvidia-smi` is missing in the container | The bind mounts in the container config, or a host driver upgrade (section 0) |
