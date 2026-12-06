"""Verification suite for the SM86 NVFP4 QSA patch (vLLM build f247de72b).

Runs inside the vLLM Qwen4 container on SM86 GPUs (RTX 3090), or on SM89+
(e.g. RTX 4080/4090) where the native-FP8 hardware comparison branch also runs.

Production geometry (verified from Qwen4-35B-A3B config.json + boot log):
  40 layers = 30 Gated DeltaNet + 10 QSA (full_attention_interval=4)
  16 Q heads / 2 KV heads, head_dim 256  -> TP=2 per-rank slice: 8 Q / 1 KV
  indexer: n_heads 4, kv_heads 1, head_dim 128, compress_ratio 4, budget 2048
  block_topk = 2048 // 4 = 512, selection width = 2048 + 3 = 2051
  attention block (page) size = 1152 tokens (mamba-aligned)

Key verification cases:
  1. init_sm86_splitk_scratch exercised before CUDA graph capture.
  2. MTP=3 verify geometry: 4 rows per request, shared block ids (skip_topk
     reuse), sequential positions -- explicit 8x4 and 16x4 parity cases.
  3. Non-vacuous store parity on SM86: pure-PyTorch RTNE reference encoder
     compared byte-for-byte; hardware FP8 comparison only when running sm_89+.
"""
import math

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import (
    _store_nvfp4_kv_kernel,
    qsa_store_nvfp4_cache,
    qsa_store_nvfp4_kv_cache,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_sm86 import (
    _qsa_nvfp4_sparse_paged_gqa_splitk_kernel,
    _select_sm86_nvfp4_config,
    init_sm86_splitk_scratch,
    qsa_nvfp4_sparse_paged_attention_sm86,
)
from vllm.platforms import current_platform

DEVICE = torch.device("cuda:0")
HEAD_DIM = 256
CACHE_HEAD_DIM = HEAD_DIM // 2 + HEAD_DIM // 16  # 144
PAGE_SIZE = 16             # unit-test geometry
PROD_PAGE_SIZE = 1152      # production attention block size (boot log)
COMPRESS_RATIO = 4         # config.indexer_compress_ratio
BLOCK_TOPK = 512           # config.indexer_budget // indexer_compress_ratio
NUM_Q_HEADS = 8            # TP=2 per-GPU slice of 16 Q heads
NUM_KV_HEADS = 1           # TP=2 per-GPU slice of 2 KV heads
MTP_ROWS_PER_REQ = 4       # num_speculative_tokens=3 -> 1 target + 3 drafts

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
    device=DEVICE,
)


def dequant_nvfp4_ref_bf16(cache_u8: torch.Tensor, chunk_pages: int = 0) -> torch.Tensor:
    """Reference PyTorch dequantizer [..., 144] -> bf16 [..., 256].

    Chunked over the leading (page) dimension to bound peak fp32/int64
    intermediates (about 32 MiB per chunk) so the suite coexists with the live
    engine's 22.3 GiB/card footprint on a 3090. chunk_pages=0 selects the chunk
    size adaptively from the page size.
    """
    shape = cache_u8.shape
    out = torch.empty(
        (*shape[:-1], HEAD_DIM), dtype=torch.bfloat16, device=cache_u8.device
    )
    n = shape[0]
    if chunk_pages <= 0:
        chunk_pages = max(16, min(256, (32 * 1024 * 1024) // (shape[1] * 128 * 8)))
    for start in range(0, n, chunk_pages):
        stop = min(start + chunk_pages, n)
        c = cache_u8[start:stop]
        packed = c[..., : HEAD_DIM // 2].to(torch.int64)
        scales = c[..., HEAD_DIM // 2:].view(torch.float8_e4m3fn).to(torch.float32)
        lo = E2M1_LUT[packed & 0x0F]
        hi = E2M1_LUT[packed >> 4]
        vals = torch.stack((lo, hi), dim=-1).reshape(
            *c.shape[:-1], HEAD_DIM // 16, 16
        )
        out[start:stop] = (vals * scales.unsqueeze(-1)).reshape(
            *c.shape[:-1], HEAD_DIM
        ).to(torch.bfloat16)
    return out


def store_nvfp4_ref_pytorch(rows: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch RTNE reference: rows [T, H, 256] -> packed NVFP4 [T, H, 144].

    Mirrors the Triton store kernel independently of it: E4M3FN scale via
    torch's RTNE cast, E2M1 codes via the same seven scaled midpoints, sign
    in bit 3, two nibbles per byte (lo = even index).
    """
    t, h, d = rows.shape
    assert d == HEAD_DIM
    rows = rows.float()
    groups = rows.reshape(t, h, d // 16, 16)
    abs_x = groups.abs()
    amax = torch.where(
        abs_x == abs_x, abs_x, torch.full_like(abs_x, float("inf"))
    ).amax(dim=-1)
    clamped = (amax * (1.0 / 6.0)).clamp(2.0 ** -9, 448.0)
    scale_f32 = clamped.to(torch.float8_e4m3fn).to(torch.float32)
    scale_bytes = torch.where(
        amax < float("inf"),
        clamped.to(torch.float8_e4m3fn).view(torch.uint8),
        torch.full_like(clamped, 0x7F, dtype=torch.uint8),
    )
    s = scale_f32.unsqueeze(-1)
    code = (
        (abs_x > 0.25 * s).int()
        + (abs_x >= 0.75 * s).int()
        + (abs_x > 1.25 * s).int()
        + (abs_x >= 1.75 * s).int()
        + (abs_x > 2.5 * s).int()
        + (abs_x >= 3.5 * s).int()
        + (abs_x > 5.0 * s).int()
    )
    sign = torch.signbit(groups).int()
    nibble = code | (sign << 3)
    nib = nibble.reshape(t, h, d // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).to(torch.uint8)
    return torch.cat([packed, scale_bytes.to(torch.uint8)], dim=-1)


def test_store_parity_vs_reference():
    """Non-vacuous store parity on SM86 -- the software encoder is compared
    byte-for-byte against a pure-PyTorch RTNE reference on ANY GPU; the native
    FP8 hardware comparison only runs when the device is sm_89+."""
    torch.manual_seed(0)
    num_tokens = 2048
    num_blocks = math.ceil(num_tokens / PAGE_SIZE) + 4
    slots = torch.randperm(
        num_blocks * PAGE_SIZE, device=DEVICE, dtype=torch.int32
    )[:num_tokens]

    k = torch.randn(
        (num_tokens, NUM_KV_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    )
    v = torch.randn(
        (num_tokens, NUM_KV_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    )
    # Stress: tiny subnormals, huge values, exact zeros.
    k[:256] *= 2.0 ** -7
    v[:256] *= 2.0 ** -8
    k[256:512] *= 150.0
    v[256:512] *= 0.0

    cache = torch.zeros(
        (num_blocks, PAGE_SIZE, NUM_KV_HEADS, CACHE_HEAD_DIM),
        dtype=torch.uint8, device=DEVICE,
    )
    qsa_store_nvfp4_cache(cache, slots, k, force_sm86=True)

    ref_rows = store_nvfp4_ref_pytorch(k)
    flat = torch.zeros(
        (num_blocks * PAGE_SIZE, NUM_KV_HEADS, CACHE_HEAD_DIM),
        dtype=torch.uint8, device=DEVICE,
    )
    flat[slots.long()] = ref_rows
    expected = flat.view(num_blocks, PAGE_SIZE, NUM_KV_HEADS, CACHE_HEAD_DIM)
    mismatches = (cache != expected).sum().item()
    assert mismatches == 0, (
        f"SM86 store != PyTorch RTNE reference: {mismatches} byte mismatches"
    )
    print("[PASS] SM86 software NVFP4 store byte-identical to pure-PyTorch RTNE reference.")

    if current_platform.has_device_capability(89):
        cache_hw = torch.zeros_like(cache)
        qsa_store_nvfp4_cache(cache_hw, slots, k, force_sm86=False)
        hw_mm = (cache != cache_hw).sum().item()
        assert hw_mm == 0, f"SM86 store != SM89 HW store: {hw_mm} mismatches"
        print("[PASS] SM86 software store byte-identical to native FP8 hardware path (sm_89).")
    else:
        print("[SKIP] native-FP8 hardware comparison needs sm_89+ (on SM86; the "
              "reference compare above already covers correctness).")

    # Fused K+V writer == two separate stores, byte-identical, any GPU.
    k2 = torch.zeros_like(cache)
    v2 = torch.zeros_like(cache)
    qsa_store_nvfp4_kv_cache(k2, v2, slots, k, v, force_sm86=True)
    k_sep = torch.zeros_like(cache)
    v_sep = torch.zeros_like(cache)
    qsa_store_nvfp4_cache(k_sep, slots, k, force_sm86=True)
    qsa_store_nvfp4_cache(v_sep, slots, v, force_sm86=True)
    assert torch.equal(k2, k_sep) and torch.equal(v2, v_sep), (
        "Fused K+V store != separate K/V stores"
    )
    print("[PASS] Fused K+V NVFP4 writer byte-identical to separate K/V stores.")


def _parity_case(batch_size, seq_len, page_size, rows_per_req=1, seed=42):
    """One SM86-kernel-vs-reference parity case. rows_per_req > 1 exercises the
    MTP verify geometry: several query rows share one request id (skip_topk
    reuse), sequential positions, ONE shared top-k block selection per request."""
    torch.manual_seed(seed)
    total_rows = batch_size * rows_per_req
    pages_per_req = math.ceil(seq_len / page_size)
    num_pages = batch_size * pages_per_req

    kv_u8 = torch.zeros(
        (num_pages, NUM_KV_HEADS, page_size, 2 * CACHE_HEAD_DIM),
        dtype=torch.uint8, device=DEVICE,
    )
    k_u8, v_u8 = kv_u8.transpose(1, 2).split(CACHE_HEAD_DIM, dim=-1)

    # Populate seq_len cache tokens per request.
    num_write = batch_size * seq_len
    req_ids = torch.arange(batch_size, device=DEVICE, dtype=torch.int32).repeat_interleave(seq_len)
    tok_ids = torch.arange(seq_len, device=DEVICE, dtype=torch.int32).repeat(batch_size)
    slots = (req_ids * pages_per_req + (tok_ids // page_size)) * page_size + (tok_ids % page_size)
    k_src = torch.randn(
        (num_write, NUM_KV_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    ) * 0.5
    v_src = torch.randn(
        (num_write, NUM_KV_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    ) * 0.5
    qsa_store_nvfp4_kv_cache(k_u8, v_u8, slots, k_src, v_src, force_sm86=True)

    # Reference BF16 cache built from the exact NVFP4-quantized K/V.
    k_ref = dequant_nvfp4_ref_bf16(k_u8)
    v_ref = dequant_nvfp4_ref_bf16(v_u8)

    block_table = torch.arange(num_pages, device=DEVICE, dtype=torch.int32).view(
        batch_size, pages_per_req
    )

    # Query rows: rows_per_req per request at sequential positions ending at seq_len-1.
    token_to_req = torch.arange(batch_size, device=DEVICE, dtype=torch.int32).repeat_interleave(rows_per_req)
    positions = (
        torch.arange(total_rows, device=DEVICE, dtype=torch.int64) % rows_per_req
    ) + (seq_len - rows_per_req)

    # One shared top-k selection per request (skip_topk reuse across verify rows).
    num_full_groups = (seq_len - 1) // COMPRESS_RATIO
    block_ids = torch.full(
        (total_rows, BLOCK_TOPK), -1, device=DEVICE, dtype=torch.int32
    )
    if num_full_groups > 0:
        k_sel = min(BLOCK_TOPK, num_full_groups)
        for r in range(batch_size):
            perm = torch.randperm(num_full_groups, device=DEVICE, dtype=torch.int32)[:k_sel]
            sel = perm.sort().values
            block_ids[r * rows_per_req:(r + 1) * rows_per_req, :k_sel] = sel

    q = torch.randn(
        (total_rows, NUM_Q_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    )
    gate = torch.randn(
        (total_rows, NUM_Q_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16
    )
    out_nvfp4 = torch.empty_like(q)
    out_ref = torch.empty_like(q)

    qsa_nvfp4_sparse_paged_attention_sm86(
        q, k_u8, v_u8, block_ids, block_table, token_to_req,
        positions, COMPRESS_RATIO, False, out_nvfp4, gate,
    )
    qsa_sparse_paged_attention(
        q, k_ref, v_ref, block_ids, block_table, token_to_req,
        False, out_ref, output_gate=gate, positions=positions, compress_ratio=COMPRESS_RATIO,
    )

    assert not torch.isnan(out_nvfp4).any(), (
        f"NaN detected at B={batch_size}, L={seq_len}, rows/req={rows_per_req}"
    )
    max_diff = (out_nvfp4.float() - out_ref.float()).abs().max().item()
    ref_is_zero = torch.allclose(out_ref.float(), torch.zeros_like(out_ref.float()), atol=1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out_nvfp4.float().flatten(), out_ref.float().flatten(), dim=0
    ).item()
    assert max_diff < 2.5e-2 and (ref_is_zero or cos > 0.9995), (
        f"Parity fail at B={batch_size}, L={seq_len}, rows/req={rows_per_req}: "
        f"max_diff={max_diff:.5f}, cos={cos:.6f}"
    )
    print(
        f"[PASS] B={batch_size:2d} L={seq_len:4d} rows/req={rows_per_req} page={page_size:4d} "
        f"| max_diff={max_diff:.5f} | cos={cos:.6f}"
    )


def test_attention_parity():
    """Doc's unit-geometry cases, run at BOTH the unit page size (16) and the
    production attention block size (1152, boot-log resolved)."""
    for page_size in (PAGE_SIZE, PROD_PAGE_SIZE):
        for batch_size, seq_len in [
            (1, 1),
            (1, 3),
            (2, 17),
            (8, 2049),
            (12, 2051),
            (32, 3003),
            (65, 2500),  # exercises the NUM_SPLITS=1 path
        ]:
            _parity_case(batch_size, seq_len, page_size, rows_per_req=1)


def test_attention_parity_mtp_verify():
    """MTP=3 verify geometry -- 4 query rows per request sharing one top-k
    selection, sequential positions. 8x4 -> splits=4 and 16x4 -> splits=2;
    both must fit the persistent scratch exactly (1024 head-rows =
    _MAX_BP_TIMES_SPLITS * group_size)."""
    for batch_size in (8, 16):
        rows = batch_size * MTP_ROWS_PER_REQ
        selection_width = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
        block_n, warps, num_tiles, num_splits = _select_sm86_nvfp4_config(
            rows, NUM_KV_HEADS, selection_width
        )
        needed = num_splits * rows * NUM_Q_HEADS
        max_head_rows = 128 * (NUM_Q_HEADS // NUM_KV_HEADS)
        assert needed <= max_head_rows, (
            f"scratch overflow at rows={rows}: needs {needed} > {max_head_rows}"
        )
        _parity_case(batch_size, 2048, PAGE_SIZE, rows_per_req=MTP_ROWS_PER_REQ, seed=7)
        print(
            f"       rows={rows}: block_n={block_n} warps={warps} tiles={num_tiles} "
            f"splits={num_splits} head_rows={needed}/{max_head_rows}"
        )


def test_cudagraph_capture_and_replay():
    """CUDA graph capture/replay test: pre-allocate the persistent scratch
    OUTSIDE capture first (mirroring Qwen4ExpQSAAttention.__init__)."""
    torch.manual_seed(7)
    pages_per_req = 160
    max_b = 16
    kv_u8 = torch.randint(
        0, 127,
        (max_b * pages_per_req, NUM_KV_HEADS, PAGE_SIZE, 2 * CACHE_HEAD_DIM),
        dtype=torch.uint8, device=DEVICE,
    )
    k_u8, v_u8 = kv_u8.transpose(1, 2).split(CACHE_HEAD_DIM, dim=-1)
    block_table = torch.arange(
        max_b * pages_per_req, device=DEVICE, dtype=torch.int32
    ).view(max_b, pages_per_req)

    init_sm86_splitk_scratch(DEVICE, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM)

    # Warmup eager pass (populates persistent scratch outside capture).
    q = torch.randn((8, NUM_Q_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    out = torch.empty_like(q)
    tok2req = torch.arange(8, device=DEVICE, dtype=torch.int32)
    pos = torch.full((8,), 2051, device=DEVICE, dtype=torch.int64)
    blk_ids = torch.arange(
        BLOCK_TOPK, device=DEVICE, dtype=torch.int32
    ).unsqueeze(0).expand(8, -1).contiguous()

    qsa_nvfp4_sparse_paged_attention_sm86(
        q, k_u8, v_u8, blk_ids, block_table, tok2req, pos,
        COMPRESS_RATIO, False, out, gate,
    )
    eager_ref = out.clone()

    # Capture CUDA Graph.
    g = torch.cuda.CUDAGraph()
    out.zero_()
    with torch.cuda.graph(g):
        qsa_nvfp4_sparse_paged_attention_sm86(
            q, k_u8, v_u8, blk_ids, block_table, tok2req, pos,
            COMPRESS_RATIO, False, out, gate,
        )

    # Interleave a different batch size eagerly, then replay graph.
    q16 = torch.randn((16, NUM_Q_HEADS, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16)
    out16 = torch.empty_like(q16)
    qsa_nvfp4_sparse_paged_attention_sm86(
        q16, k_u8, v_u8,
        torch.arange(BLOCK_TOPK, device=DEVICE, dtype=torch.int32).unsqueeze(0).expand(16, -1).contiguous(),
        block_table, torch.arange(16, device=DEVICE, dtype=torch.int32),
        torch.full((16,), 2051, device=DEVICE, dtype=torch.int64),
        COMPRESS_RATIO, False, out16, torch.randn_like(q16),
    )
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_ref), "CUDA Graph replay diverged from eager output!"
    print("[PASS] CUDA Graph capture + interleaved eager + replay bit-identical.")


def test_aot_compile_sm86():
    """AOT-compile the split-K kernel for GPUTarget('cuda', 86, 32) and report
    registers/spills/SMEM per config bucket (SM86 caps opt-in SMEM at 99 KB).
    Covers unit geometry (PAGE_SIZE=16) and production geometry (PAGE_SIZE=1152).
    If spills > 0 shows up at num_stages=2, re-run with num_stages=1 -- Ampere
    SM86 often drops spills to zero there with negligible latency impact."""
    target = GPUTarget("cuda", 86, 32)
    selection_width = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1  # 2051
    configs = sorted({
        _select_sm86_nvfp4_config(b, NUM_KV_HEADS, selection_width)
        for b in (1, 2, 8, 16, 32, 48, 64, 65)
    })

    print("\n--- SM86 AOT Compilation Report (RTX 3090, 99 KB SMEM cap) ---")
    for page_size in (PAGE_SIZE, PROD_PAGE_SIZE):
        for block_n, warps, num_tiles, num_splits in configs:
            out_ty = "*bf16" if num_splits == 1 else "*fp32"
            src = ASTSource(
                fn=_qsa_nvfp4_sparse_paged_gqa_splitk_kernel,
                signature={
                    "q_ptr": "*bf16",
                    "k_cache_ptr": "*u8",
                    "v_cache_ptr": "*u8",
                    "indices_ptr": "*i32",
                    "positions_ptr": "*i64",
                    "block_table_ptr": "*i32",
                    "token_to_req_ptr": "*i32",
                    "partial_output_ptr": out_ty,
                    "partial_lse_ptr": out_ty,
                    "output_ptr": "*bf16",
                    "softmax_scale": "fp32",
                    "output_gate_ptr": "*bf16",
                    "stride_q_row": "i32",
                    "stride_q_head": "i32",
                    "stride_k_block": "i32",
                    "stride_k_token": "i32",
                    "stride_k_head": "i32",
                    "stride_v_block": "i32",
                    "stride_v_token": "i32",
                    "stride_v_head": "i32",
                    "stride_indices_row": "i32",
                    "stride_positions": "i32",
                    "stride_table_req": "i32",
                    "stride_output_row": "i32",
                    "stride_output_head": "i32",
                    "stride_output_gate_row": "i32",
                    "stride_output_gate_head": "i32",
                    "num_rows": "i32",
                    "num_cache_blocks": "i32",
                    "num_requests": "i32",
                },
                constexprs={
                    "TOPK": selection_width,
                    "BLOCK_TOPK": BLOCK_TOPK,
                    "COMPRESS_RATIO": COMPRESS_RATIO,
                    "PAGE_SIZE": page_size,
                    "PAGE_TABLE_WIDTH": 65536,
                    "GROUP_SIZE": NUM_Q_HEADS // NUM_KV_HEADS,
                    "HEAD_DIM": HEAD_DIM,
                    "NUM_QUERY_HEADS": NUM_Q_HEADS,
                    "NUM_SPLITS": num_splits,
                    "NUM_TILES": num_tiles,
                    "BLOCK_M": 16,
                    "BLOCK_N": block_n,
                },
            )
            compiled = triton_compile(src, target=target, options={"num_warps": warps, "num_stages": 2})
            init_handles = getattr(compiled, "_init_handles", None)
            if init_handles is not None:
                init_handles()  # loads the cubin; populates n_regs/n_spills
            meta = compiled.metadata
            smem = getattr(meta, "shared", -1)
            regs = getattr(compiled, "n_regs", -1)
            spills = getattr(compiled, "n_spills", -1)
            print(
                f"  page={page_size:4d} splits={num_splits:2d} BLOCK_N={block_n} warps={warps} -> "
                f"regs={regs}, spills={spills}, smem={smem} B"
            )
            assert smem <= 99 * 1024, f"Exceeded SM86 99 KB shared memory limit: {smem} B"

    # Fused store kernel AOT for SM86 (software-encoder path).
    store_src = ASTSource(
        fn=_store_nvfp4_kv_kernel,
        signature={
            "k_cache": "*u8", "v_cache": "*u8", "slots": "*i32",
            "keys": "*bf16", "values": "*bf16",
            "stride_k_block": "i32", "stride_k_token": "i32", "stride_k_head": "i32",
            "stride_v_block": "i32", "stride_v_token": "i32", "stride_v_head": "i32",
            "stride_key_row": "i32", "stride_key_head": "i32", "stride_key_dim": "i32",
            "stride_val_row": "i32", "stride_val_head": "i32", "stride_val_dim": "i32",
            "num_blocks": "i32",
        },
        constexprs={"PAGE_SIZE": PAGE_SIZE, "HEAD_DIM": HEAD_DIM, "HAS_NATIVE_FP8": False},
    )
    store_compiled = triton_compile(store_src, target=target, options={"num_warps": 4})
    init_handles = getattr(store_compiled, "_init_handles", None)
    if init_handles is not None:
        init_handles()
    print(
        f"  fused_store_kv -> regs={getattr(store_compiled, 'n_regs', -1)}, "
        f"spills={getattr(store_compiled, 'n_spills', -1)}, "
        f"smem={getattr(store_compiled.metadata, 'shared', -1)} B"
    )
    print("[PASS] All SM86 AOT builds succeeded within 99 KB SMEM.")


if __name__ == "__main__":
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
    print("Production geometry: page=1152, block_topk=512, compress_ratio=4, "
          "8Q/1KV per rank, head_dim=256, MTP=3 verify groups")
    test_store_parity_vs_reference()
    test_attention_parity()
    test_attention_parity_mtp_verify()
    test_cudagraph_capture_and_replay()
    test_aot_compile_sm86()
    print("\nALL TESTS PASSED - SM86 NVFP4 QSA patch verified on real hardware.")