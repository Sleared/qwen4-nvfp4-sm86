# Post-Mortem: Porting Qwen4's NVFP4 KV Cache to Ampere (SM86 / Dual RTX 3090) — 1.54× KV Capacity at Single-Stream Parity, Faster Under Swarm

**Date:** December 6, 2026  
**Hardware:** Dual RTX 3090 (Ampere `sm_86`, 24 GB each, 250 W cap), i7-4790K pinned at 3.0 GHz (no turbo, stock cooler), 32 GB DDR3, MSI Z97 Gaming 5 (PCIe 3.0 x8/x8, PHB, no P2P), SATA SSD.  
**Model:** `qwen4-35b-a3b-heretic-w4a16` (INT4 W4A16 routed experts, 1M native context, `MTP=3`, 4 MP vision, PLE n-gram table disk-offloaded to SATA SSD).  
**Engine:** vLLM `v0.1.dev26393+gf247de72b` (Python 3.14, FlashInfer 0.7.6, TP=2).  
**Outcome:** Booted clean on the first try because we caught seven rakes in preflight. KV cache pool jumped **1.54×** (**1,147,160 → 1,765,324 tokens, +53.9%, 1.68× at 1M context**) at **single-stream speed parity** (official 3-run step rate `68.20` vs `67.53`, decode `123.51` vs `126.45` — opposite signs = tie within MTP `temp=0.7` noise). A 4-round back-to-back soak (**>1.85M prompt tokens**) held dead-flat decode from **9.8K → 203.7K tokens (142.6 → 144.5 tok/s)**, **72/72 (100%)** exact needle recall up to **407K live concurrent KV**, and **576–618 tok/s** at 16-lane swarm with **0 preemptions** and **0 CPU throttles**.

---

## 1. The Pitch ("We might be about to do something very stupid")

Qwen4-35B-A3B was trained with native NVFP4 QAT on its KV cache, but vLLM explicitly blocks `--kv-cache-dtype nvfp4` on Ampere (`sm_86`):

```python
elif cap < (8, 9) or cap.major not in (8, 9, 10):
    raise NotImplementedError("NVFP4 KV cache requires sm_89+ ...")
```

On dual RTX 3090s running TP=2 with `--kv-cache-dtype fp8`, our KV pool sat at **1,147,160 tokens** (1.09× of the 1M context window) — plenty for a couple of sessions, tight once you spin up an 8–16 agent swarm with real context lengths.

The obvious objection to NVFP4 on SM86 is: *"Ampere has no native FP4 tensor cores and no hardware FP8 (`float8_e4m3fn`) conversion instructions (`cvt.rn.satfinite.e4m3x2.f32`). Software dequantization will crater your decode speed."*

Except Qwen4-35B-A3B has a structural quirk that flips the economics completely: **QSA (Sparse Attention)**.
- Only **10 of 40 layers** even have a KV cache (the other 30 are Gated DeltaNet recurrent layers).
- For every decode step, the QSA indexer picks at most **top-512 compressed blocks** (`compress_ratio=4`), bounding the attention read to **≤ 2,051 tokens per request per layer**, regardless of whether the prompt is 8K or 1M tokens.

Reading 2,051 tokens of NVFP4 KV cache (4.5 bits/element: 2 E2M1 nibbles per byte + 1 E4M3FN scale per 16 elements = 144 bytes/head vs 256 bytes/head for FP8) means we move **44% less KV bytes across GDDR6X**, and we only ever have to dequantize a tiny fixed window in registers before handing BF16 tiles to Ampere's native BF16 tensor cores.

Even better: on a 12-year-old 3.0 GHz i7-4790K, vLLM decode is heavily sensitive to CPU kernel-launch overhead. Stock `qsa.py` launches two separate Triton store kernels per layer (one for K, one for V). Fusing K+V into a single writer cuts store launches in half across all 10 QSA layers + the MTP draft layer.

So we decided to build a **3-file read-only bind-mount overlay** for the live Docker container:
1. `qsa.py` — relax the SM86 gate, switch to fused K+V store, pre-allocate split-K scratch at model init.
2. `qsa_nvfp4.py` — software RTNE `FP32 → E4M3FN` encoder, fused K+V writer, and an SM86 dispatch intercept before the `flashinfer.sparse` import.
3. `qsa_nvfp4_sm86.py` — a custom fused SM86 Triton split-K sparse paged attention kernel.

---

## 2. How the Math Works on 2020 Silicon

### A. Software RTNE `FP32 → E4M3FN` Block-Scale Encoder (`_fp32_to_e4m3_pos_sm86`)
NVFP4 packs 16 elements per group with one positive `E4M3FN` scale (`amax / 6.0`, clamped to `[2^-9, 448.0]`). On `sm_89+`, Triton emits hardware `fp8e4nv` casts. On `sm_86`, Triton refuses to compile `tl.float8e4nv`.

We replaced the scale cast with exact round-to-nearest-even (RTNE) bit manipulation in Triton:
- **Subnormals** (`val < 2^-6`): `cvt.rni.f32.f32` on `val * 512.0` gives exact IEEE RTNE directly into the 3-bit subnormal mantissa.
- **Normals** (`val >= 2^-6`): extract IEEE-754 FP32 bits, add `0x7FFFF + ((bits >> 20) & 1)` (exact RTNE bias + tie-to-even LSB), shift down by 20, rebias exponent from 127 → 7, saturate at `0x7E` (448.0).

Verified byte-for-byte against both a 40,014-case exhaustive Python reference and an in-container pure-PyTorch RTNE encoder on real RTX 3090 silicon — **0 bit mismatches** across subnormals, tie boundaries, zeros, and saturation.

### B. Zero-LUT In-Register `E2M1 → FP16` Unpack
Rather than hitting shared memory or register-indexed LUTs for every nibble during attention, all 16 `E2M1` codes map cleanly into IEEE-754 `FP16` with pure bit shifts and one multiply:

```python
fp16_bits = ((nibble & 0x8) << 12) | ((nibble & 0x7) << 9)
val = fp16_bits.to(tl.float16, bitcast=True) * 16384.0
```

Why this works: `E2M1` has 1 sign bit, 2 exponent bits (bias 1), and 1 mantissa bit. Shifting the 3 magnitude bits left by 9 places them into the top of FP16's mantissa/exponent field at `2^-14` scaling — including subnormals `0.0` and `0.5`! Multiplying by `2^14 = 16384.0` rescales all 16 codes (normal, subnormal, and signed zero) **exactly**, with zero branches, zero LUTs, and zero overflow risk.

Block scales (`E4M3FN`) are decoded using vLLM's own inline-PTX `_maybe_dequant` helper (which produces `scale * 2^-8` in FP16) multiplied by `256.0`, then broadcast across each 16-element group and cast to `bfloat16` right before `tl.dot` on Ampere's BF16 tensor cores.

### C. Schedule Tuned for 82 SMs + Persistent Scratch
- Fixed `BLOCK_N = 32`, `num_warps = 4` across all configs. This keeps `_maybe_dequant`'s `pack=4` inline PTX at **4 elements per thread** on `(32, 16)` scale tiles and keeps shared memory at **25,856 bytes (25.2 KB)** — roughly a quarter of Ampere's 99 KB cap.
- Dynamic split-K (`splits ∈ {1, 2, 4, 8, 16, 32}`) capped so `base_programs * num_splits <= 128`, fitting inside a single **~1 MiB persistent FP32 scratch buffer** per `(device, group_size, head_dim)` shared across all CUDA graph captures (`[1, 2, 4, 8, 16, 24, 32, 48, 64]`).
- Merges partials via vLLM's own `_qsa_merge_splitk_kernel` (passing `NUM_SPLITS` as a constexpr — something the container's build required that an earlier draft omitted).

---

## 3. Every Trap, Bug, and False Assumption We Hit

### Trap 1: The "3.0–3.5× Capacity Gain" Illusion
The original design doc advertised a 3.0–3.5× KV cache boost. That math compared NVFP4 against a **BF16** baseline. We were already running `--kv-cache-dtype fp8` with a `bf16` indexer and `bfloat16` DeltaNet SSM state. Doing the exact per-GPU byte math across all **11 QSA layers** (10 main + 1 MTP draft, `1 KV head/rank`, `head_dim=256`, indexer `head_dim=128`, `compress_ratio=4`):
- **FP8 + BF16 indexer:** `11 × 512 B` (main KV) + `11 × (128 × 2 / 4) = 704 B` (compressed indexer) = **6,336 B/tok** (`7.30 MB` per 1,152-token block × `1,024` blocks = `6.961 GiB` — exact match to the boot log's `6.96 GiB`).
- **NVFP4 + BF16 indexer:** `11 × 288 B` (`3,168 B` main KV) + `704 B` (compressed indexer) = **3,872 B/tok** (`4.46 MB` per 1,152-token block × `1,596` blocks = `6.630 GiB` — exact match to the boot log's `6.63 GiB`).

At equal pool VRAM that gives `6,336 / 3,872 = 1.636×`; actual boot landed at **1,765,324 tokens (1.54× over FP8, 1.68× at 1M context)** because the NVFP4 boot retained `0.33 GiB` more PyTorch transient activation reservation (`6.63` vs `6.96 GiB`) plus the fixed DeltaNet/ring-buffer slice.

### Trap 2: Container Drift vs. Upstream PR #71659
Our running container (`v0.1.dev26393+gf247de72b`) is a vLLM nightly/dev build — commit `f247de72ba79b767ef778ec3b8ae042f77f56c13` — and it used **Python 3.14**, not Python 3.12. Blindly bind-mounting files anchored to PR #71659 head would have silently patched the wrong paths or broken container-specific code:
- Container `qsa.py` had an extra `SM12x` / CAKE branch right above the `sm_8x` `elif` gate at line 463.
- Container `qsa_nvfp4.py` shifted the `flashinfer.sparse` import to line 376 and added backend selection below it.
- Container `_qsa_merge_splitk_kernel` required `NUM_SPLITS` as a constexpr.
- **Lesson:** Always `docker exec ... tar czf -` the actual files out of the running container and diff against them before writing a single patch line.

**Accessing this nightly build.** It is public on Docker Hub. Our layered image was built on the `vllm/vllm-openai:qwen4` tag (amd64 digest `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`; CUDA 13.2.1, `TORCH_CUDA_ARCH_LIST` includes `8.6`/SM86, entrypoint `vllm serve`):

```bash
# Exact base image this overlay was verified against:
docker pull vllm/vllm-openai:qwen4
# Immutable, digest-pinned alternative:
docker pull vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
# Sanity-check the build you pulled:
docker run --rm --entrypoint python3 vllm/vllm-openai:qwen4 -c "import vllm; print(vllm.__version__)"
# -> expect v0.1.dev26393+gf247de72b
```

Current nightlies ship as `vllm/vllm-openai:nightly` (with commit-pinned tags like `nightly-<sha>` alongside). If your nightly is newer than `f247de72b`, re-extract and re-diff the QSA files before mounting — the drift traps above are exactly what bites.

### Trap 3: `is_cake_qsa_available() == True` on SM86 Is a Lie (Sort Of)
During preflight we probed `is_cake_qsa_available()` inside the container on our RTX 3090 and it printed `True`. For a minute we thought FlashInfer's CAKE NVFP4 kernel might be a free drop-in fallback on SM86.

Not so: `is_cake_qsa_available()` only checks whether the `cake_qsa_nvfp4` Python module and C++/AOT sources exist in the wheel. Per FlashInfer's spec, CAKE targets **Blackwell (`SM100/103/107/120`)**; on `SM80–SM90`, FlashInfer routes NVFP4 to `backend="default"`, which launches an extra `expand_qsa_block_indices` kernel and allocates a `[rows, 2052]` logical-indices tensor on every QSA layer. Our fused Triton kernel expands block indices directly in registers with zero per-layer allocations.

### Trap 4: The One-Word Typo That Broke Multi-Tile Attention
On the very first RTX 3090 preflight run:
- Short shapes (`L=1`, `L=3`, `L=17`) passed with `max_diff = 0.00000`, `cos = 1.000000`.
- `B=8, L=2049` blew up: `max_diff = 0.326`, `cos = 0.139`.

We wrote a 127-line standalone pure-PyTorch ground-truth debugger (`debug_sm86_parity.py`) to isolate the kernel from vLLM's reference path. The diagnostic signature jumped right off the screen:
- At `L=65`: `cos = 0.70` (~32/65 token overlap).
- At `L=2049`: `cos = 0.115` (~32/2049 token overlap).

Every tile was attending to the **same first 32 tokens**. One glance at the inner loop:
```python
# BUG: passed fixed 0..31 offsets instead of tile*BLOCK_N + offsets
token_ids = qsa_selected_tokens(..., column_offsets, ...)
# FIX:
token_ids = qsa_selected_tokens(..., columns, ...)
```
One word fixed; all 14/14 parity cases (`page=16` and production `page=1152`, `B=1..65`, `L=1..3003`) immediately snapped to `max_diff <= 0.00024` and `cos >= 0.999996`.

### Trap 5: Vacuous Store Tests & Unpopulated Triton Register Counts
Two sneaky test-harness bugs we caught before go-live:
1. Calling `qsa_store_nvfp4_cache(..., force_sm86=False)` on an RTX 3090 still sees `has_device_capability(89) == False` — so comparing `force_sm86=True` vs `force_sm86=False` on SM86 silently compared the software encoder against **itself**! Fixed by writing a pure-PyTorch RTNE encoder as the ground truth on SM86 and gating the native-FP8 hardware check to `sm_89+`.
2. `triton.compiler.compile()` leaves `compiled.n_regs` and `compiled.n_spills` at `-1` until `compiled._init_handles()` actually loads the cubin onto the CUDA device and queries `cuFuncGetAttribute`. (Also: adaptive chunking in `dequant_nvfp4_ref_bf16` let the entire preflight suite run inside the remaining ~1.18 GiB of VRAM *while the production FP8 engine stayed up holding 22.33 GiB/card*.)

### Trap 6: The Pre-Boot Catch — `profile_run` Never Reaches Your Kernel
This one would have risked a nasty mid-boot surprise. Our first draft put `init_sm86_splitk_scratch(...)` only inside `qsa_nvfp4_paged_attention`, assuming vLLM's eager `profile_run` would populate the persistent scratch before CUDA graph capture (`cudagraph_num_of_warmups: 0`).

Reading `Qwen4ExpQSAAttention._run_qsa` in the container's `qsa.py` caught the lie:
```python
if not isinstance(metadata, dict):
    # Profiling/dummy run: ...
    output.zero_()
    return
```
During `profile_run`, `attn_metadata` is `None`, so `_run_qsa` returns early and **never calls `self.impl.forward` or `qsa_nvfp4_paged_attention`**. Plus `qwen4_exp_qsa_warmup.py` skips `is_nvfp4` layers. If capture had started without an eager split-K hit, all 9 graph sizes × 10 QSA layers would have fallen back to allocating separate graph-private FP32 scratch buffers (~60–90 MiB wasted VRAM).

**Fix:** Moved `init_sm86_splitk_scratch(topk_indices_buffer.device, self.num_heads, self.num_kv_heads, self.head_dim)` directly into `Qwen4ExpQSAAttention.__init__` right after `self.impl` creation. The ~1 MiB scratch buffer is now guaranteed live at model init before any forward pass or capture.

### Trap 7: Testing Real `MTP=3` Verify Geometry
With `MTP=3`, every active request submits **4 query rows** sharing a single `request_id` (`token_to_req`) and top-k block selection (`skip_topk` reuse) at sequential positions `[L, L+1, L+2, L+3]`. Standard unit tests map rows 1:1 to requests and never test shared `token_to_req`.

Adding explicit `8×4` (32 rows → `splits=4`) and `16×4` (64 rows → `splits=2`) verify tests proved both fit our scratch cap (`1024/1024` head-rows, zero slack!) and hit `max_diff=0.00024` / `cos=0.999996`.

---

## 4. Production Verification (2026-12-06)

After taking a full rollback snapshot (`docker commit` + 9.7 GB `docker save` + kit tarball, keeping `restart: "no"` enforced across compose and container), we booted the patched container via `start_new.sh`:

- **Boot to `/health`:** 360 s on the very first attempt (model load from SATA SSD + JIT warmup + capture).
- **Backends:** `QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]` confirmed active on **both** the main model (10 QSA layers) and the `Qwen4ExpMTP` draft layer.
- **CUDA Graphs:** `9/9` piecewise, `7/7` full, `9/9` prefill piecewise, `7/7` prefill full, `11/11` decode full — all captured clean in **13 s** (`0.62 GiB`). Zero capture errors, zero eager fallbacks, zero `memory mapping failed` warnings.
- **KV Pool:** **1,765,324 tokens** (`1,596` blocks @ 1,152 tokens/block, `6.63 GiB`/card, **1.68×** concurrency at 1,048,576 context) — up from 1,147,160 (1.09×). Idle VRAM: `21,291 / 21,287 MiB`.
- **Official 3-run clean baseline (`bench-qwen4.py`, exact same 400-tok `temp=0.7` `enable_thinking=False` harness as the FP8 baseline):**
  - **Engine step rate:** **68.20 med / 68.38 mean steps/s** (`68.20 / 68.17 / 68.76`) vs FP8 **67.53 steps/s** (+1.0%).
  - **Decode tok/s:** **123.51 med / 123.68 mean** (`120.70 / 126.84 / 123.51`, warm TTFT `0.193 / 0.207 s`) vs FP8 `126.45 med` (`121.15–129.25`, warm TTFT `0.197 s`) — step rate slightly up while median tok/s is slightly down means **single-stream parity** within `temp=0.7` MTP sampling variance (`25.5–28.5%` / `1.77–1.86 tok/step` vs `26.5–30.3%` / `1.79–1.91 tok/step`).
  - **Thermals & power:** CPU `41–44 °C` (**0 throttles**), GPUs `47 °C / 36 °C` pinned at `250 W` (`91%` util), UPS peak **66%** (vs 67% FP8).
- **4-Round Back-to-Back Soak (>1.85M prompt tokens, unique prompts, no restarts):**
  - **Deep single-stream needle ladder (up to 203.7K):** `9,856` tok (`142.6 tok/s`, 1/1), `40,794` tok (`140.2 tok/s`, 1/1), `81,506` tok (`139.6 tok/s`, 1/1), `127,356` tok (`144.7 tok/s`, 3/3), `165,548` tok (`144.0 tok/s`, 3/3), and `203,740` tok (`144.5 tok/s`, 3/3) — **dead-flat decode across a 20.7× context span**.
  - **Sustained B=16 swarm (256 tok/lane, distinct tasks):** `618.4` (R1) / `585.1` (R2) / `576.8` (R3, `thinking=True`) / `590.4` (R4) tok/s aggregate (vs `453.6` FP8); official 400-tok step rate held at `68.0–68.8 steps/s` in every round.
  - **Escalating heavy concurrent swarms:** `12×19K` (`227,476` tok, 12/12 needles), `16×16.5K` (`264,952` tok, 16/16), `16×20K` (`325,852` tok, 16/16), and `16×25K` (`407,052` tok, 16/16) — **72/72 exact needle hits (100%)**, **0 preemptions**, **0 CPU throttles** (peaked at 70 °C on stock cooler; GPUs 70 / 66 °C @ 250 W; UPS 65–66%), and `kv_after = 0.000` with zero VRAM leak (`22,581 → 22,605 MiB` allocator high-water mark).

Why didn't software dequant hurt single-stream speed — and why did 16-lane swarm actually speed **up**? Two reasons working together:
1. Moving 44% less KV bandwidth per sparse read (144 B/head vs 256 B/head) while hiding the register-only bit-shift dequant behind GDDR6X latency.
2. Our fused `qsa_store_nvfp4_kv_cache` writer eliminated 11 Triton kernel launches per decode step — real relief on a 3.0 GHz Haswell CPU.

---

## 5. What's Left (Optional Phase 2)

1. **Indexer FP8 (`--attention-config.indexer_kv_dtype fp8`):** Currently kept in `bf16` because `qsa_indexer.py:369` hits Triton's `fp8e4nv` error on SM86. Because `QSACompressedKeyCache` is already compressed by `compress_ratio=4` (`11 × 128 × 2 / 4 = 704 B/tok` in `bf16` vs `352 B/tok` in `fp8`), moving it to `fp8` reduces per-token KV from `3,872 → 3,520 B/tok` (`-9.09%`), yielding **+10.0% capacity (+176.5K tokens → ~1.94M tokens / 1.85× at 1M at the same 6.63 GiB pool)** — lower ROI than main KV NVFP4. Note two SM86 implementation details: (a) `_fp32_to_e4m3_pos_sm86` is unsigned (positive-only for NVFP4 scales), whereas compressed indexer keys are **signed** RMSNormed vectors, so it needs a ~3-line sign-bit extension; and (b) SM86 lacks hardware `fp8 × fp8` `tl.dot`, so the indexer logits kernel would have to unpack FP8 keys back to `bf16` in registers across all `seq_len / 4` compressed blocks on every decode step. *(Skip `mxfp4` on the indexer — Qwen4's recipe validates `fp8`, and un-QAT 4-bit quantization on top-k block selection risks silent recall drops for minimal VRAM gain.)*
2. **Register-spill check & `num_stages=1` tune:** Now that `_init_handles()` is wired into `test_qsa_nvfp4_sm86.py`, check `n_spills` on SM86; if `> 0`, test `num_stages=1` on the split-K kernel.
3. **High-batch split threshold:** At 48–64 rows (12–16 active agents under `MTP=3`), `_select_sm86_nvfp4_config` currently chooses `splits=2`. Benchmarking `splits=1` (skipping 11 merge kernel launches per step on the 4790K) is a one-line flip (`bp <= 64` → `bp <= 32`).
