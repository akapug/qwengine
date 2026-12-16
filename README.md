<div align="center">

<img src="assets/qwengine-2.0-preview.png" alt="qwengine 2.0 — 1,618 tok/s decode, 32K pp/s prefill, 2.1s load" width="100%" />

# qwengine 2.0

**High-throughput C++20 / CUDA inference engine for Qwen4-35B-A3B (NVFP4) on NVIDIA Blackwell, Ada, and Ampere GPUs.**

[![Release](https://img.shields.io/badge/Version-2.0-00C853.svg?style=flat-square)](#whats-new-in-qwengine-20)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.4+-76B900.svg?style=flat-square&logo=nvidia&logoColor=white)](#requirements)
[![Architecture](https://img.shields.io/badge/Arch-sm__86_|_sm__89_|_sm__120a-111111.svg?style=flat-square)](#requirements)
[![NVFP4 Model](https://img.shields.io/badge/%F0%9F%A4%97-NVFP4_v3_Model-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
[![GGUF Models](https://img.shields.io/badge/%F0%9F%A4%97-Imatrix_GGUFs-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)

[What's New in 2.0](#whats-new-in-qwengine-20) · [Quick Start](#quick-start) · [Features](#features) · [Benchmarks](#benchmarks) · [Recurrent Looping (`--loop`)](#recurrent-depth-looping---loop) · [Model Quality](#default-checkpoint-v3) · [Developer Guide](#developer-guide)

<br/>

| RTX 5090 Prefill | RTX 5090 / 4090 / 3090 Peak Decode | Cold Load Time | Actual Refusals (v3) |
| :---: | :---: | :---: | :---: |
| **31.8K–32.0K tok/s** | **1,618 / 843 / 506 tok/s** | **~2.1 s** (`2.6 s` ready) | **0.9%** (`3/340`) |

</div>

---

## What's New in qwengine 2.0

A major, **100% lossless** performance and systems overhaul across prefill, decode, speculation, startup, and memory:

- **~2.5× faster prefill (`31.8K–32.0K tok/s` default FP8 on RTX 5090):** 1×64 block-scaled FP8 `m16n8k32` GEMMs with overlapped `cp.async` tail, 2-term residual NVFP4 grouped MoE prefill (`1.88×`), Tensor Core BF16 GDN prefill (`5.2×`), native FP8 E4M3 `QK^T` + 4-query dense QSA prefill, fused 12-bit radix QSA indexer, and VRAM-staged async mid-prefill snapshots.
- **+35% to +55% faster decode (`405 tok/s` plain · `1,100 tok/s` uncached · `1,618 tok/s` cached coding · `912 tok/s` sampled):** software-pipelined FP8 SIMT + exact `T=1..8` CUDA graphs (`C3/C5/C6/C7`), NVFP4-quantized DFlash2 MLP & `o_proj` (`-88 MiB` VRAM), greedy confidence-adaptive verify trimming, threshold-bounded top-20 sampling, fused GDN gating, 19.2 KB 3-CTA/SM K8V8 QSA decode, and a bounded cross-request suffix cache.
- **~2× faster startup (`~4.5 s → 2.1 s` load / `2.6 s` ready):** parallel double-buffered safetensors loader + idle-only zero-copy PLE page-cache prewarm + async work-stealing PLE gather overlapped behind Layer 0.
- **Smarter memory & agent caching:** CUDA VMM demand-paged KV cache (`-1.32 GiB` startup VRAM at 128K) + `--ctx auto`, multi-branch full KV/GDN prefix cache for diverging agent turns, opt-in disk-backed persistent KV prefix cache (`--kv-cache-dir`), and opt-in FLy entropy-gated relaxed speculation (`--spec-relaxed`).
- **Ampere / Ada upgrades:** fused Q/K norm + RoPE + KV append across `K8V4`, `K4V4`, and `BF16` (`-20%` stage) and portable PRMT NVFP4 codecs for `sm_86`/`sm_89`.

---

## Quick Start

Install `qwengine` with a self-contained private CUDA 13.4 toolchain, the pinned NVFP4 checkpoint (`46.1 GB`), and the **DFlash2** speculative drafter (`0.8 GB`, auto-enabled out of the box):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

Select **1** to build and download the model, then **5** to install the `qwengine` CLI:

```bash
qwengine start    # start OpenAI-compatible server on http://127.0.0.1:8004/v1
qwengine status   # check /health, /v1/models, and GPU memory
qwengine logs -f  # stream server logs
qwengine stop     # stop server and free VRAM
qwengine update   # pull updates, rebuild, and delta-download only changed shards
```

### Requirements

- **GPU:** NVIDIA GPU with >= 24 GB VRAM and driver >= 580 (CUDA 13.4):
  - **Blackwell (`sm_120a`, >= 32 GB):** RTX 5090 / RTX PRO 6000 — native FP4/FP8/cluster/PDL kernels, `256K` default context (`23.85 GiB` VRAM)
  - **Ada (`sm_89`, 24–48 GB):** RTX 4090 / L40S — native FP8 + bit-exact PRMT NVFP4 decode, `64K` default context on 24 GB (`20.91 GiB` VRAM with DFlash2; full `256K` `k8v8` fits at `22.45 GiB` with `--prefill-chunk 512`)
  - **Ampere (`sm_86`, 24–48 GB):** RTX 3090 / 3090 Ti / RTX A6000 — Ampere BF16/FP16 MMA + bit-exact PRMT NVFP4 & fast FP8 decode, `64K` default context on 24 GB (`20.91 GiB` with DFlash2; `128K` `k8v4` at `21.32 GiB`; full `256K` `k8v8` at `22.45 GiB` with `--prefill-chunk 512`)
  - The installer (`bash setup.sh`) auto-detects your GPU and lets you confirm or pick a target (`QWENGINE_CUDA_ARCH=auto|86|89|120a`).
- **RAM:** >= 32 GB (64 GB recommended on 24–32 GB GPUs; 48–96+ GB GPUs automatically hold the 19.1 GiB PLE table in VRAM)
- **OS:** Linux `x86_64`

---

## Features

| Capability | Details |
| :--- | :--- |
| **Zero-Conversion Loading** | Parallel double-buffered loader reads Hugging Face NVFP4 safetensors directly in **~2.1 s** (`2.6 s` runtime ready) with all 10,240 MoE experts resident in VRAM. |
| **Native DFlash2 Speculation** | Auto-downloaded 5-layer block-diffusion drafter (NVFP4 MLP + `o_proj`, confidence-adaptive verify, cross-request suffix cache) reaching **506 tok/s** (3090), **644–843 tok/s** (4090), and **1,100–1,618 tok/s** (5090); built-in MTP fallback when disabled. |
| **Demand-Paged 256K Context** | CUDA VMM demand-paged KV cache + `--ctx auto` (`20.67 GiB` at startup, `-1.32 GiB` saved at 128K); fits full `256K` on 24–32 GB GPUs and auto-loads VRAM-resident PLE on 48–96+ GB GPUs. |
| **Multi-Branch & Disk Prefix Cache** | Full KV/GDN prefix snapshots across diverging agent branches, VRAM-staged async mid-prefill snapshots, and opt-in disk persistence across restarts via `--kv-cache-dir`. |
| **Recurrent Looping (`--loop`)** | Native CUDA-graphed `T=2/3` Open-Channel v4 loop bridges (`22.8 MiB`) with DFlash2 & prefix-cache reuse; off by default. |
| **OpenAI & Anthropic APIs** | Streaming SSE `/v1/chat/completions` and `/v1/messages` (Claude Code compatible), `reasoning_effort` (`xhigh`/`high`/`low`/`off`), tool calling, and opt-in `--spec-relaxed`. |
| **Delta Model Upgrades** | `qwengine update` hashes local shards and downloads only changed files (~14.8 GB instead of 46.1 GB). |

---

## Benchmarks

Measured on a single **NVIDIA GeForce RTX 5090** (`sm_120a`, CUDA 13.4, `--kv k8v8 --dense fp8 --prefill-chunk 4096`, **qwengine 2.0**):

| Decode Workload | No Spec | DFlash2 (`auto`, uncached) | DFlash2 (`auto`, suffix cache) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | — | **1,100 tok/s** | **1,618 tok/s** |
| `coding-turn2` (greedy) | — | **720 tok/s** *(861 w/ A16 prefill)* | **1,592 tok/s** |
| `coding-turn1` (sampled) | — | **912 tok/s** | — |
| `coding-turn2` (sampled) | — | **820 tok/s** | — |
| `pp512 + tg256` (plain) | **405 tok/s** | — | — |

| Prefill Scaling (`k8v8`, FP8 default) | `pp512` | `pp1024` | `pp2048` | `pp4096` | `pp8192` | `pp12288` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090 (`qwengine 2.0`)** | 17,468 tok/s | 26,036 tok/s | **31,750 tok/s** | **31,770 tok/s** | **31,082 tok/s** | **32,034 tok/s** |

> Uncached rows set `QWENGINE_SUFFIX_CACHE=0` to isolate pure DFlash2 throughput; default suffix caching is enabled out of the box and accelerates repeated/agentic coding patterns up to **1,618 tok/s**. All default modes are 100% lossless (`2.09 s` base load + `0.16 s` DFlash2 = `2.6 s` runtime ready).

Measured on a single **NVIDIA GeForce RTX 4090** (`sm_89`, 24 GB, CUDA 13.4, `--kv k8v8 --dense fp8 --ctx 65536 --prefill-chunk 2048`):

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 222 tok/s | 420 tok/s | **644 tok/s** |
| `coding-turn2` (greedy) | 222 tok/s | 387 tok/s | **469 tok/s** |
| `pp4096 + tg256` | 214 tok/s *(11.3K pp/s)* | 354 tok/s | **528 tok/s** *(11.1K pp/s)* |
| `pp32768 + tg256` | 213 tok/s *(11.0K pp/s)* | **843 tok/s** | **835 tok/s** *(10.8K pp/s)* |

Measured on a single **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GB, CUDA 13.4, `--kv k8v8 --dense fp8 --ctx 65536 --prefill-chunk 2048`):

| Workload | No Spec (`20.53 GiB`) | MTP (`21.14 GiB`) | DFlash2 (`20.91 GiB`) |
| :--- | :---: | :---: | :---: |
| `coding-turn1` (greedy) | 177 tok/s | 330 tok/s | **506 tok/s** |
| `coding-turn2` (greedy) | 180 tok/s | 313 tok/s | **320 tok/s** |
| `pp1024 + tg256` | 184 tok/s *(4.9K pp/s)* | — | — |
| `pp4096 + tg256` | 178 tok/s *(5.0K pp/s)* | — | — |
| `pp16384 + tg256` | 174 tok/s *(4.9K pp/s)* | — | — |

> On 24 GB cards (RTX 3090 / 4090), DFlash2 automatically keeps its `242.5 MiB` selector codebooks in pinned host memory (`256.4 MiB` VRAM total), fitting **full `256K` `k8v8` + DFlash2** at **`22.45 GiB`** (`--ctx 262144 --prefill-chunk 512 --kv k8v8`) or **`128K` `k8v4` + DFlash2** at **`21.32 GiB`** (`--ctx 131072 --prefill-chunk 2048 --kv k8v4`).

---

## Recurrent-Depth Looping (`--loop`)

Recurrent-depth looping executes middle layers multiple passes per token using a **22.8 MiB** zero-LoRA Open-Channel v4 bridge (compatible with [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) `mlx`/`sushi` sidecars). **Off by default (`T=1`)** and toggleable anytime.

### Enable or Disable

```bash
# Enable T=3 looping on the background server (or T=2 for lower latency)
QWENGINE_LOOP_DIR=/path/to/loop-adapter QWENGINE_LOOP_DEPTH=3 qwengine restart

# Disable looping (return to standard T=1)
unset QWENGINE_LOOP_DIR QWENGINE_LOOP_DEPTH && qwengine restart
```

> To persist looping across restarts, add `QWENGINE_LOOP_DIR` and `QWENGINE_LOOP_DEPTH=3` (and optionally `QWENGINE_LOOP_CD_OMEGA=0.15`) to `~/.config/qwengine/env`. Remove them or set `QWENGINE_LOOP_DEPTH=1` to disable.

### Depth Trade-Offs (RTX 5090 + DFlash2)

| Mode | Adapter VRAM | 256K Ctx VRAM | `coding-turn1` | Long-Reasoning Decode |
| :--- | :---: | :---: | :---: | :---: |
| `T=1` *(off, default)* | `0 MiB` | `23.85 GiB` | `718 tok/s` | `650–715 tok/s` |
| `T=2` | `22.5 MiB` | `25.39 GiB` | `672 tok/s` | `~530 tok/s` |
| `T=3` | `22.8 MiB` | `26.54 GiB` | `558 tok/s` | `410–450 tok/s` |

---

## Default Checkpoint (v3)

`qwengine` pins [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated) (**v3 Ultra-Low Refusal**), editing only 7 BF16 Gated DeltaNet matrices while keeping all 10,240 NVFP4 routed experts and the 21.3 GB FP8 PLE/MTP shard byte-identical to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).

| Held-Out Benchmark | Untouched Base | Abliterated v1 | **Abliterated v3 (Default)** |
| :--- | :---: | :---: | :---: |
| **Actual Refusals** (`340` prompts) | `83.8%` (`285`) | `10.0%` (`34`) | **`0.9%` (`3/340`)** *(`2.1%` incl. 4 caps)* |
| **KL Divergence vs Base** *(ans / text)* | `0.0000` / `0.0000` | `0.0289` / `0.0048` | **`0.0131` / `0.0033`** *(`97.4%` top-1)* |
| **LiveCodeBench v6** (`60`, greedy) | — | — | **`41/60` (`68.3%`, hard `14/27`)** |
| **AIME 2024 + 2025** (`60`, `seed=42`) | — | — | **`53/60` (`88.3%`)** |
| **Math / Code / MCQ Capability** | `44/44` | `44/44` | **`44/44` (`100%`)** |
| **OpenAI API Tool-Calling Suite** | — | — | **`7/7` PASS** *(parallel, SSE, 16.8K edit)* |

> Want untouched base weights? Pass `--model-dir` or set `QWENGINE_MODEL_DIR` to [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
> Using `llama.cpp`, Ollama, or LM Studio? Companion imatrix GGUFs (`IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`) are at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

---

## Developer Guide

<details>
<summary><strong>Manual Build & Tests</strong></summary>

```bash
# Release build — Blackwell sm_120a (RTX 5090 / PRO 6000)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j

# Release build — Ampere sm_86 (RTX 3090 / 3090 Ti / A6000) or Ada sm_89 (RTX 4090)
cmake --preset release-sm86 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset release-sm86 -j

# Unit & GPU kernel tests (use dev-sm86 for sm_86)
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j && ctest --preset dev --output-on-failure
```

</details>

<details>
<summary><strong>Native Windows Build (no WSL / Docker)</strong></summary>

Requires an RTX 3090 / 4090 / 50-series GPU (`sm_86`, `sm_89`, or `sm_120a`) with a current driver, Python 3.10+, and **Visual Studio 2022 Build Tools** (*Desktop development with C++*). The CUDA 13.4 toolkit comes from NVIDIA's pip wheels pinned in `runtime-manifest.json` into a private `.toolchain\` folder; nothing is installed system-wide.

```bat
:: one time: private CUDA toolkit + CMake/Ninja + cuBLAS import libraries
powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1

:: build (auto-detects GPU arch via nvidia-smi, or pass e.g. 86 / 89 / 120a)
scripts\windows\build.bat

:: serve (download the checkpoint with scripts\download_model.py or huggingface-cli first)
build\apps\qwengine-serve.exe --model-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated ^
  --dflash-dir C:\models\Qwen4-35B-A3B-NVFP4-Abliterated\dflash2 --ctx 262144 --port 8004
```

File I/O uses Win32 (`ReadFile` positional reads, `CreateFileMapping` for the PLE table, `VirtualAlloc` for host regions) behind `src/core/sysio.h`; Linux behaviour is unchanged.

</details>

<details>
<summary><strong>Direct CLI, Server, Loop & Benchmark Flags</strong></summary>

```bash
# CLI generation (add --loop <dir> --loop-depth 3 to enable looping; --no-thinking to disable thinking)
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --reasoning-effort low --max-new 512 --stats \
  --prompt "Explain how Gated DeltaNet differs from softmax attention."

# HTTP server: OpenAI (GET /health, GET /v1/models, POST /v1/chat/completions) and
# Anthropic Messages (POST /v1/messages, POST /v1/messages/count_tokens; usable as
# ANTHROPIC_BASE_URL for Claude Code and other Anthropic-protocol clients)
# Optional 2.0 flags: --ctx auto | --kv-cache-dir ~/.cache/qwengine-kv | --spec-relaxed 0.5/1.2
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 --port 8004 --ctx auto

# Benchmarks
./build/apps/qwengine-bench \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --coding-chat -r 3 --spec auto
```

</details>

---

## Credits & License

- **Base Model:** [Qwen](https://huggingface.co/Qwen) (`Qwen/Qwen4-35B-A3B`)
- **NVFP4 Quantization:** [Integral Inference](https://huggingface.co/Integral-Inference) (`Integral-Inference/Qwen4-35B-A3B-NVFP4`)
- **Loop Bridge Format & Phase-A Adapter:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT License)
- **qwengine 2.0 Community Contributors:** [@monsterlag](https://github.com/monsterlag) (PR #4 — 2-term NVFP4 MoE, TC GDN & QSA prefill), [@saddestmartian](https://github.com/saddestmartian) (PR #12 — INT8 A8W8 dense GEMMs; PRs #8, #9, #11, #15), [@SSHdotCodes](https://github.com/SSHdotCodes) (PR #17 — deferred GDN fold), [@challi1337](https://github.com/challi1337) (PR #20)

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
