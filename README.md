# Qwen4-35B-A3B NVFP4 KV Cache on Ampere (SM86 / Dual RTX 3090)

**A 3-file read-only overlay for vLLM that unlocks Qwen4's native NVFP4 QAT KV cache on 2020 Ampere GPUs (RTX 3090 / SM86) — no image rebuild required.**

Stock vLLM explicitly blocks `--kv-cache-dtype nvfp4` below Ada/Hopper (`sm_89+`) because NVFP4 stores block scales in `float8_e4m3fn` and dispatches decode through FlashInfer paths that assume `sm_89+`. Because Qwen4-35B-A3B uses QSA sparse attention (only 10 of 40 layers keep KV cache, and the indexer caps active decode attention at top-512 blocks = 2,048 tokens + up to 3 partial-block tokens), software NVFP4 encoding + fused in-register Triton dequantization on SM86 BF16 tensor cores delivers **+53.9% (1.54×) more KV cache capacity (+618K tokens)** at **single-stream speed parity** with stock FP8 — and scales faster under 16-lane concurrent swarm load.

## Measured Results (2× RTX 3090, TP=2, i7-4790K @ 3.0 GHz, PCIe 3.0 x8/x8)

Model: `qwen4-35b-a3b-heretic-w4a16` (INT4 W4A16 routed experts, 1M native context, `MTP=3` speculative decoding, 4 MP vision ON, PLE n-gram table offloaded to SATA SSD).

| Metric | Stock `--kv-cache-dtype fp8` | Patched `--kv-cache-dtype nvfp4` (SM86) | Delta |
|---|---|---|---|
| **GPU KV Cache Pool** | 1,147,160 tokens (1.09× at 1M) | **1,765,324 tokens (1.68× at 1M)** | **+618,164 tok (+53.9%)** |
| **Idle VRAM / 3090** | ~22,330 MiB | **21,291 / 21,287 MiB** | ~1 GiB headroom |
| **CUDA Graphs (`[1..64]`)** | FULL_AND_PIECEWISE | **All captured clean in 13 s (0.62 GiB)** | 0 errors / 0 fallbacks |
| **Official 3-Run Step Rate** *(400 tok, temp 0.7)* | 67.53 steps/s | **68.20 med / 68.38 mean steps/s** | Parity *(+1.0%)* |
| **Official 3-Run Decode** *(400 tok, temp 0.7)* | 126.45 med (121.2–129.3) | **123.51 med** (120.7–126.8; warm TTFT 0.193 s) | Parity *(MTP temp=0.7 noise)* |
| **MTP=3 Acceptance** *(official 400-tok harness)* | 26.5–30.3% (1.79–1.91 tok/step) | **25.5–28.5% (1.77–1.86 tok/step)** | Parity |
| **8-Lane Swarm** *(256 tok/lane, distinct tasks)* | ~303–380 tok/s agg | **453.6 tok/s agg** (58.8 wall / 61.8 decode per lane) | Faster |
| **16-Lane Swarm** *(256 tok/lane, distinct tasks)* | 453.6 tok/s agg (33.9/lane) | **618.4 tok/s agg** (40.1 wall / 42.2 decode per lane) | **+36.3%** *(541.7 at 200 tok/lane)* |
| **Thermals & UPS Load** *(official 3-run)* | CPU 51–58 °C (0 thr), UPS 67% | **CPU 41–44 °C (0 thr), GPUs 47/36 °C, UPS 66%** | Cool & stable |

### Deep-Context Multi-Needle & 4-Round Back-to-Back Soak Test (Live SM86 NVFP4)

Four consecutive rounds totaling **>1.85M prompt tokens** (unique prompts, zero prefix-cache hits, no restart between rounds), pushing single-stream context up to **203.7K tokens** (3 needles at 25% / 50% / 75% depth) and concurrent 16-lane swarm pressure up to **407K live tokens**:

| Test | Prompt Tokens | TTFT (Prefill) | Decode Speed | Recall | Preemptions |
|---|---|---|---|---|---|
| **~10K Needle** *(R1)* | 9,856 | 1.97 s | **142.6 tok/s** | **1/1 exact** | 0 |
| **~41K Needle** *(R1)* | 40,794 | 8.20 s | **140.2 tok/s** | **1/1 exact** | 0 |
| **~81K Needle** *(R1)* | 81,506 | 16.39 s | **139.6 tok/s** | **1/1 exact** | 0 |
| **~127K 3-Needle** *(R2)* | 127,356 | 25.75 s *(4,947 tok/s)* | **144.7 tok/s** | **3/3 exact** | 0 |
| **~165K 3-Needle** *(R3)* | 165,548 | 34.14 s *(4,848 tok/s)* | **144.0 tok/s** | **3/3 exact** | 0 |
| **~204K 3-Needle** *(R4)* | 203,740 | 42.61 s *(4,781 tok/s)* | **144.5 tok/s** | **3/3 exact** | 0 |
| **12-Lane Swarm** *(R1)* | **227,476** *(concurrent)* | 49.34 s span | ~4,610 tok/s prefill | **12/12 exact** | **0** |
| **16-Lane Swarm** *(R2)* | **264,952** *(concurrent)* | 54.54 s span | ~4,858 tok/s prefill | **16/16 exact** | **0** |
| **16-Lane Swarm** *(R3)* | **325,852** *(concurrent)* | 67.27 s span | ~4,844 tok/s prefill | **16/16 exact** | **0** |
| **16-Lane Swarm** *(R4)* | **407,052** *(concurrent)* | 83.87 s span | ~4,853 tok/s prefill | **16/16 exact** | **0** |

**4-round soak summary:**
- **Needle recall:** **72 / 72 exact hits (100.0%)** up to 203.7K single-stream and 407K live concurrent KV.
- **Flat decode latency:** **142.6 → 144.5 tok/s** across a **20.7×** context increase (9.8K → 203.7K tokens) — zero degradation because QSA caps every decode read at ≤2,051 tokens.
- **Sustained B=16 swarm throughput:** `618.4` (R1) / `585.1` (R2) / `576.8` (R3, `thinking=True`) / `590.4` (R4) tok/s aggregate; official 400-tok step rate held rock-steady at **68.0–68.8 steps/s** across all four rounds.
- **Stability & thermals:** **0 preemptions**, **0 CPU throttles** (peaked at 70 °C on stock cooler; GPUs 70 / 66 °C @ 250 W; UPS 65–66%), and `kv_after = 0.000` after every round (zero VRAM leak: `22,581 → 22,605 MiB` allocator high-water mark).

## Test Hardware & Stack

- **GPUs:** 2× NVIDIA GeForce RTX 3090 (24 GB each, Ampere `sm_86`, 250 W power cap/card, TP=2, no NVLink, `NCCL_P2P_DISABLE=1`, `--disable-custom-all-reduce`)
- **CPU:** Intel Core i7-4790K (Haswell, 4C/8T, pinned at 3.0 GHz `no_turbo=1` on stock air cooler)
- **Motherboard / PCIe:** MSI Z97 Gaming 5 (PCIe 3.0 x8/x8, PHB topology)
- **System RAM:** 32 GB DDR3
- **Storage:** 2.5" SATA SSD (model weights + Qwen4 PLE n-gram table via `--engram-config {"disk_offload":true}`; no NVMe)
- **PSU:** 1200 W
- **Serving Stack:** vLLM `v0.1.dev26393+gf247de72b` (Python 3.14, FlashInfer 0.7.6), `cudagraph_capture_sizes=[1,2,4,8,16,24,32,48,64]`, `MTP=3` speculative decoding, `--mamba-ssm-cache-dtype bfloat16`, `--attention-config.indexer_kv_dtype bf16`, 4 MP vision enabled

## Repository Layout

```text
qwen4-nvfp4-sm86/
├── LICENSE                    # Apache 2.0 (matches vLLM)
├── README.md                  # Quickstart and results summary
├── POSTMORTEM.md              # Full engineering post-mortem (architecture, bugs, traps, lessons)
├── patches/                   # Drop-in files for vLLM build f247de72b (Python 3.14)
│   ├── qsa.py                 # Gate relaxed to sm_80+, fused K+V call, __init__ scratch pre-alloc
│   ├── qsa_nvfp4.py           # Software RTNE FP32->E4M3FN encoder, fused K+V writer, SM86 intercept
│   └── qsa_nvfp4_sm86.py      # Fused SM86 Triton split-K sparse paged attention kernel
├── diffs/                     # Unified diffs against container vLLM commit f247de72b
│   ├── qsa.py.patch
│   └── qsa_nvfp4.py.patch
└── tests/                     # Hardware verification suite + standalone ground-truth debugger
    ├── test_qsa_nvfp4_sm86.py
    └── debug_sm86_parity.py
```

## Quickstart (Docker Compose Bind-Mount Overlay)

Tested against `vllm/vllm-openai` build `v0.1.dev26393+gf247de72b` (Python 3.14; adjust `/usr/local/lib/python3.14/...` if your image uses Python 3.12).

> **Running a different vLLM commit?** Do **not** blind-mount the full `patches/qsa.py` and `patches/qsa_nvfp4.py` files — upstream QSA evolves fast and line drift will silently break container-specific branches. Instead:
> 1. Extract your live container's files: `docker exec YOUR_CONTAINER tar czf - -C /usr/local/lib/python3.14/dist-packages/vllm models/qwen4_exp > qsa-extract.tar.gz`
> 2. Port the 4 small touchpoints shown in `diffs/qsa.py.patch` and `diffs/qsa_nvfp4.py.patch` onto your extracted files (SM86 gate relaxation, `__init__` scratch pre-alloc, software RTNE encoder + fused K+V writer, and the SM86 dispatch intercept before `flashinfer.sparse`).
> 3. Drop in `patches/qsa_nvfp4_sm86.py` alongside them and verify with `tests/test_qsa_nvfp4_sm86.py` before restarting production.

### 1. Run the Hardware Preflight First (Read-Only, No Model Load)

```bash
docker run --rm --gpus all --entrypoint bash \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$PWD/patches/qsa.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro" \
  -v "$PWD/patches/qsa_nvfp4.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py:ro" \
  -v "$PWD/patches/qsa_nvfp4_sm86.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_sm86.py:ro" \
  -v "$PWD/tests/test_qsa_nvfp4_sm86.py:/tmp/test_qsa_nvfp4_sm86.py:ro" \
  YOUR_VLLM_IMAGE \
  -c 'python3 /tmp/test_qsa_nvfp4_sm86.py'
```

Expected output: byte-identical RTNE store parity, byte-identical fused K+V writer, 14/14 attention parity cases (`page=16` and `page=1152`) at `max_diff <= 0.00024` / `cos >= 0.999996`, MTP=3 verify cases (32 and 64 rows), bit-identical CUDA graph replay, and 13/13 SM86 AOT builds at `25,856 B` shared memory (against the 99 KB Ampere ceiling).

### 2. Mount Into `docker-compose.yml`

```yaml
    volumes:
      - ./patches/qsa.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:ro
      - ./patches/qsa_nvfp4.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py:ro
      - ./patches/qsa_nvfp4_sm86.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_sm86.py:ro
    command:
      # ... your existing Qwen4 flags ...
      - --kv-cache-dtype
      - nvfp4
      - --mamba-ssm-cache-dtype
      - bfloat16
      - --attention-config.indexer_kv_dtype
      - bf16
```

**Important:** Keep `--attention-config.indexer_kv_dtype bf16` unless you also patch `qsa_indexer.py:369` (`_qsa_mqa_paged_uniform_kernel` still hits Triton's `fp8e4nv` compile error on SM86).

## Does This Work on Non-Qwen Models?

- **Drop-in files:** No — these three files target `vllm/models/qwen4_exp/nvidia/` (Qwen4's QSA sparse backend, top-k block selection, and sigmoid output gate).
- **Kernel primitives:** Yes — the software RTNE `FP32 → E4M3FN` encoder (`_fp32_to_e4m3_pos_sm86`) and zero-LUT `E2M1 → FP16` register unpack are generic and can be wired into vLLM's standard v1 Triton attention backend for dense GQA models (~300–500 lines). Note that Qwen4 was trained with native NVFP4 QAT on its KV cache; for non-QAT models (Llama, Gemma, Qwen3), prefer `nvfp4_4over6` or a rotation-based 4-bit scheme to preserve long-context recall, and watch register spills closely when unpacking full dense sequences across 40–80 layers.

## Deep Dive

Read [POSTMORTEM.md](./POSTMORTEM.md) for the full writeup: the math behind the bit-exact software E4M3FN encoder and E2M1 nibble→FP16 unpack, why FlashInfer's `is_cake_qsa_available()` lied to us, the `profile_run` CUDA-graph trap caught 10 minutes before boot, and the one-word typo that broke multi-tile attention.

## Attributions & Acknowledgments

This overlay is built on the following open-source work, credited here per their
licenses:

- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm)) — Apache 2.0.
  The serving engine this patch targets. `patches/qsa.py` and `patches/qsa_nvfp4.py`
  are derivative works of vLLM's Qwen4-Exp QSA implementation; they retain vLLM's
  SPDX headers (`Apache-2.0`, "Copyright contributors to the vLLM project"), and
  `diffs/` documents every modification per Apache 2.0 §4(b). This repository's
  LICENSE (Apache 2.0) matches vLLM's.
- **NVIDIA QSA — vLLM PR #71659** — the upstream QSA (Qwen Sparse Attention) design
  and NVFP4 KV cache work (`qsa_nvfp4.py`, PrimTS attention, CAKE kernels) that this
  overlay extends down to SM86.
- **Qwen4-35B-A3B** (Qwen team, Alibaba) — Apache 2.0. The base model whose native
  NVFP4 QAT KV cache and QSA sparse attention this patch unlocks on Ampere.
- **Qwen4-35B-A3B-Heretic-W4A16** ([darrellbest](https://huggingface.co/darrellbest/Qwen4-35B-A3B-Heretic-W4A16))
  — the INT4 W4A16 checkpoint used for every measurement in this repo, derived from
  Qwen4-35B-A3B.
- **Heretic** ([p-e-w/heretic](https://github.com/p-e-w/heretic)) — the training-free
  model-modification tool behind the abliterated checkpoint above.
- **FlashInfer** ([flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer))
  — Apache 2.0. The attention kernel library whose NVFP4/PrimTS and CAKE paths the SM86
  kernel interops with (and whose `is_cake_qsa_available()` the post-mortem discusses).
- **Triton** ([triton-lang/triton](https://github.com/triton-lang/triton)) — MIT. The
  kernel language the fused SM86 split-K sparse paged attention kernel
  (`patches/qsa_nvfp4_sm86.py`) is written in.

Thanks to the vLLM, Qwen, NVIDIA, FlashInfer and Triton communities for the open
implementations this work stands on.
