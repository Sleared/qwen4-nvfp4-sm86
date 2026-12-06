# SPDX-License-Identifier: Apache-2.0
"""Fused SM86 (Ampere) Triton split-K sparse paged attention for QSA NVFP4 KV.

SM86 (RTX 3090) has no native FP4/FP8 tensor-core conversion, so NVFP4 KV
bytes are unpacked in registers: E2M1 values via the nibble->FP16 bit-trick
((n&8)<<12 | (n&7)<<9, exact for all 16 codes), E4M3FN block scales via
ops.qsa._maybe_dequant's inline-PTX decoder (x2^-8, rescaled by 2^8).

Split-K schedule is tuned for 82-SM RTX 3090s (sm_86): BLOCK_N=32 / num_warps=4
everywhere keeps _maybe_dequant's pack=4 inline PTX at exactly 4 elements per
thread, and base_programs*num_splits <= 128 keeps the persistent scratch pair
(~1 MiB FP32 per device) sized for the live capture ladder [1,2,4,8,16,24,32,48,64].
"""

from __future__ import annotations

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    _maybe_dequant,
    _qsa_merge_splitk_kernel,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)
from vllm.triton_utils import tl, triton

# _select_sm86_nvfp4_config guarantees base_programs * num_splits <= 128 whenever
# num_splits > 1. One persistent ~1 MiB FP32 scratch pair per (device, group_size,
# head_dim) eliminates per-token torch.empty allocator calls and keeps stable
# pointers across FULL_AND_PIECEWISE CUDA Graph captures.
_MAX_BP_TIMES_SPLITS = 128
_SPLITK_SCRATCH: dict[
    tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]
] = {}


def init_sm86_splitk_scratch(
    device: torch.device,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Pre-fill the persistent scratch OUTSIDE CUDA graph capture (idempotent).

    Called from the SM86 intercept in qsa_nvfp4_paged_attention on the first
    eager forward (profile_run), so every captured graph size shares one buffer
    pair instead of falling back to graph-private allocations during capture.
    """
    group_size = num_heads // num_kv_heads
    key = (device, group_size, head_dim)
    if key in _SPLITK_SCRATCH:
        return
    max_head_rows = _MAX_BP_TIMES_SPLITS * group_size
    po = torch.empty((max_head_rows, head_dim), dtype=torch.float32, device=device)
    pl = torch.empty((max_head_rows,), dtype=torch.float32, device=device)
    _SPLITK_SCRATCH[key] = (po, pl)


def _get_splitk_scratch(
    device: torch.device,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_splits: int,
    num_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    group_size = num_heads // num_kv_heads
    key = (device, group_size, head_dim)
    bufs = _SPLITK_SCRATCH.get(key)
    needed_head_rows = num_splits * num_rows * num_heads
    max_head_rows = _MAX_BP_TIMES_SPLITS * group_size

    if bufs is None:
        # Never stash a graph-private allocation into module state.
        if torch.cuda.is_current_stream_capturing() or needed_head_rows > max_head_rows:
            return (
                torch.empty(
                    (num_splits, num_rows, num_heads, head_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.empty(
                    (num_splits, num_rows, num_heads),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        po = torch.empty((max_head_rows, head_dim), dtype=torch.float32, device=device)
        pl = torch.empty((max_head_rows,), dtype=torch.float32, device=device)
        bufs = (po, pl)
        _SPLITK_SCRATCH[key] = bufs

    po, pl = bufs
    if needed_head_rows > po.shape[0]:
        return (
            torch.empty(
                (num_splits, num_rows, num_heads, head_dim),
                dtype=torch.float32,
                device=device,
            ),
            torch.empty(
                (num_splits, num_rows, num_heads),
                dtype=torch.float32,
                device=device,
            ),
        )
    return (
        po[:needed_head_rows].view(num_splits, num_rows, num_heads, head_dim),
        pl[:needed_head_rows].view(num_splits, num_rows, num_heads),
    )


def _select_sm86_nvfp4_config(
    num_rows: int,
    num_kv_heads: int,
    num_columns: int,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for 82-SM RTX 3090."""
    # Fixed BLOCK_N=32, num_warps=4 (128 threads): (32, 16) scale tile has 512 bytes
    # = exactly 4 bytes/thread for _maybe_dequant's pack=4 inline PTX, while keeping
    # register/SMEM usage comfortably inside SM86's 99 KB limit.
    block_n = 32
    num_warps = 4
    num_tiles = triton.cdiv(num_columns, block_n)
    base_programs = num_rows * num_kv_heads
    if base_programs <= 2:
        target_splits = 32
    elif base_programs <= 8:
        target_splits = 16
    elif base_programs <= 16:
        target_splits = 8
    elif base_programs <= 32:
        target_splits = 4
    elif base_programs <= 64:
        target_splits = 2
    else:
        target_splits = 1
    num_splits = min(target_splits, num_tiles)
    return block_n, num_warps, num_tiles, num_splits


@triton.jit
def _e2m1_nibbles_to_fp16(nibbles_u8):
    # Maps every 4-bit E2M1 code to exact fp16(val * 2^-14), then rescales by 2^14.
    u = nibbles_u8.to(tl.uint16)
    bits = ((u & 0x8) << 12) | ((u & 0x7) << 9)
    return bits.to(tl.float16, bitcast=True) * tl.full((), 16384.0, tl.float16)


@triton.jit
def _dequant_nvfp4_tile(
    packed_u8,
    scales_u8,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # packed_u8: [BLOCK_N, HEAD_DIM // 2], scales_u8: [BLOCK_N, HEAD_DIM // 16]
    scales_fp16 = _maybe_dequant(scales_u8) * tl.full((), 256.0, tl.float16)
    s_broad = tl.reshape(
        tl.broadcast_to(scales_fp16[:, :, None], (BLOCK_N, HEAD_DIM // 16, 8)),
        (BLOCK_N, HEAD_DIM // 2),
    )
    lo = _e2m1_nibbles_to_fp16(packed_u8 & 0x0F) * s_broad
    hi = _e2m1_nibbles_to_fp16(packed_u8 >> 4) * s_broad
    return tl.reshape(tl.join(lo, hi), (BLOCK_N, HEAD_DIM)).to(tl.bfloat16)


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_nvfp4_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_positions,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(positions_ptr + row * stride_positions)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    half_offsets = tl.arange(0, HEAD_DIM // 2)
    scale_offsets = HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(
            indices_ptr + row * stride_indices_row,
            position,
            columns,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (selected_token >= 0)
            & (selected_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)

        # Coalesced K load + register dequantize
        k_base = (
            k_cache_ptr
            + safe_page[:, None] * stride_k_block
            + page_offset[:, None] * stride_k_token
            + kv_head * stride_k_head
        )
        k_packed = tl.load(k_base + half_offsets[None, :], mask=valid[:, None], other=0)
        k_scales = tl.load(
            k_base + scale_offsets[None, :], mask=valid[:, None], other=0
        )
        keys = _dequant_nvfp4_tile(k_packed, k_scales, BLOCK_N, HEAD_DIM)

        scores = tl.dot(query, tl.trans(keys)) * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )

        # Coalesced V load + register dequantize (non-overlapping lifetime with K)
        v_base = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
        )
        v_packed = tl.load(v_base + half_offsets[None, :], mask=valid[:, None], other=0)
        v_scales = tl.load(
            v_base + scale_offsets[None, :], mask=valid[:, None], other=0
        )
        values = _dequant_nvfp4_tile(v_packed, v_scales, BLOCK_N, HEAD_DIM)

        accumulator = tl.dot(
            probabilities.to(tl.bfloat16),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None], accumulator * inv_normalizer[:, None], 0.0
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


def qsa_nvfp4_sparse_paged_attention_sm86(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    use_prefill_config: bool,
    out: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fused SM86 NVFP4 QSA sparse paged attention (0 MiB KV scratch)."""
    del use_prefill_config  # Schedule is purely wave-driven on SM86.
    if not q.shape[0]:
        return out
    head_dim = q.shape[2]
    num_kv_heads = k_cache.shape[2]
    group_size = q.shape[1] // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_topk = block_ids.shape[1]
    selection_width = qsa_selection_width(block_topk, compress_ratio)

    block_n, partial_warps, num_tiles, num_splits = _select_sm86_nvfp4_config(
        q.shape[0], num_kv_heads, selection_width
    )

    output_gate_view = gate.reshape(q.shape)
    if output_gate_view.stride(2) != 1:
        output_gate_view = output_gate_view.contiguous()

    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        partial_output, partial_lse = _get_splitk_scratch(
            q.device, q.shape[1], num_kv_heads, head_dim, num_splits, q.shape[0]
        )

    _qsa_nvfp4_sparse_paged_gqa_splitk_kernel[(q.shape[0], num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        block_ids,
        positions,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        head_dim**-0.5,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_ids.stride(0),
        positions.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=False,
    )
    return out


__all__ = [
    "_dequant_nvfp4_tile",
    "_qsa_nvfp4_sparse_paged_gqa_splitk_kernel",
    "_select_sm86_nvfp4_config",
    "init_sm86_splitk_scratch",
    "qsa_nvfp4_sparse_paged_attention_sm86",
]