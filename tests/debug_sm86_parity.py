"""Standalone debug: SM86 NVFP4 QSA kernel vs PURE-PYTORCH ground truth.

Isolates the kernel from the container reference kernel and the test harness.
Ground truth: dequantize the NVFP4 cache with the verified PyTorch reference,
attend in fp32 with torch.softmax, apply the sigmoid gate. Runs on any CUDA
GPU (e.g. sm_86 RTX 3090 or sm_89 RTX 4080). Prints per-case diagnostics.
"""
import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_kv_cache
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_sm86 import (
    _select_sm86_nvfp4_config,
    qsa_nvfp4_sparse_paged_attention_sm86,
)

DEV = torch.device("cuda:0")
HEAD_DIM = 256
CACHE_HEAD_DIM = 144
PAGE = 16
RATIO = 4
TOPK_BLOCKS = 512
NQ = 8
NKV = 1

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32, device=DEV,
)


def deq(c: torch.Tensor) -> torch.Tensor:
    """NVFP4 [..., 144] -> bf16 [..., 256] (verified reference dequantizer)."""
    packed = c[..., : HEAD_DIM // 2].to(torch.int64)
    scales = c[..., HEAD_DIM // 2:].view(torch.float8_e4m3fn).to(torch.float32)
    lo, hi = E2M1[packed & 0x0F], E2M1[packed >> 4]
    vals = torch.stack((lo, hi), -1).reshape(*c.shape[:-1], HEAD_DIM // 16, 16)
    return (vals * scales.unsqueeze(-1)).reshape(*c.shape[:-1], HEAD_DIM).to(torch.bfloat16)


def run_case(name, B, L, n_blocks_selected, seed=1234):
    torch.manual_seed(seed)
    pages_per_req = -(-L // PAGE)
    num_pages = B * pages_per_req

    kv = torch.zeros((num_pages, NKV, PAGE, 2 * CACHE_HEAD_DIM), dtype=torch.uint8, device=DEV)
    k_u8, v_u8 = kv.transpose(1, 2).split(CACHE_HEAD_DIM, dim=-1)

    req = torch.arange(B, device=DEV).repeat_interleave(L)
    tok = torch.arange(L, device=DEV).repeat(B)
    slots = (req * pages_per_req + tok // PAGE) * PAGE + tok % PAGE
    k_src = torch.randn((B * L, NKV, HEAD_DIM), device=DEV, dtype=torch.bfloat16) * 0.5
    v_src = torch.randn((B * L, NKV, HEAD_DIM), device=DEV, dtype=torch.bfloat16) * 0.5
    qsa_store_nvfp4_kv_cache(k_u8, v_u8, slots, k_src, v_src, force_sm86=True)

    k_bf = deq(k_u8).reshape(num_pages * PAGE, NKV, HEAD_DIM)
    v_bf = deq(v_u8).reshape(num_pages * PAGE, NKV, HEAD_DIM)

    R = B  # one query row per request at position L-1 (like the failing case)
    q = torch.randn((R, NQ, HEAD_DIM), device=DEV, dtype=torch.bfloat16)
    gate = torch.randn((R, NQ, HEAD_DIM), device=DEV, dtype=torch.bfloat16)
    positions = torch.full((R,), L - 1, device=DEV, dtype=torch.int64)
    token_to_req = torch.arange(R, device=DEV, dtype=torch.int32)
    block_table = torch.arange(num_pages, device=DEV, dtype=torch.int32).view(B, pages_per_req)

    block_ids = torch.full((R, TOPK_BLOCKS), -1, device=DEV, dtype=torch.int32)
    block_ids[:, :n_blocks_selected] = torch.arange(n_blocks_selected, device=DEV, dtype=torch.int32)

    # Selection the kernel will derive (qsa_selected_tokens): blocks 0..n-1 ->
    # tokens b*4+j for j in 0..3, plus the open-group tail token(s).
    visible = L // RATIO
    n_expanded = min(visible, n_blocks_selected) * RATIO
    sel = [b * RATIO + j for b in range(min(visible, n_blocks_selected)) for j in range(RATIO)]
    sel += list(range(visible * RATIO, L))  # causal tail

    out = torch.empty_like(q)
    bn, warps, tiles, splits = _select_sm86_nvfp4_config(R, NKV, TOPK_BLOCKS * RATIO + RATIO - 1)
    qsa_nvfp4_sparse_paged_attention_sm86(
        q, k_u8, v_u8, block_ids, block_table, token_to_req,
        positions, RATIO, False, out, gate,
    )

    # Pure-torch fp32 ground truth per row.
    expected = torch.empty_like(out)
    for r in range(R):
        idx = torch.tensor(
            [(r * pages_per_req + t // PAGE) * PAGE + t % PAGE for t in sel],
            device=DEV, dtype=torch.long,
        )
        scores = (q[r].float() @ k_bf[idx].float().squeeze(1).mT) * (HEAD_DIM ** -0.5)
        p = torch.softmax(scores, dim=-1)
        o = p @ v_bf[idx].float().squeeze(1)
        expected[r] = (o * torch.sigmoid(gate[r].float())).to(torch.bfloat16)

    diff = (out.float() - expected.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), expected.float().flatten(), dim=0
    ).item()
    print(f"[{name}] B={B} L={L} blocks={n_blocks_selected} sel_tokens={len(sel)} "
          f"schedule=(bn={bn},warps={warps},tiles={tiles},splits={splits})")
    print(f"    max_diff={diff.max().item():.6f}  mean_diff={diff.mean().item():.6f}  cos={cos:.6f}")
    per_row = diff.amax(dim=(1, 2))
    print(f"    per-row max_diff: {[round(x, 5) for x in per_row.tolist()]}")
    if diff.max().item() > 2.5e-2:
        print(f"    MISMATCH sample row0 head0 dims0-5:")
        print(f"      kernel:    {[round(x, 4) for x in out[0, 0, :6].float().tolist()]}")
        print(f"      expected:  {[round(x, 4) for x in expected[0, 0, :6].float().tolist()]}")
        # Split-level probe: which rows/splits diverge?
        bad_heads = (diff[0].amax(dim=1) > 2.5e-2).nonzero().flatten().tolist()
        print(f"      bad heads in row0: {bad_heads}")
    else:
        print("    PASS vs pure-torch ground truth.")
    return diff.max().item()


def main():
    print(f"Device: {torch.cuda.get_device_name(0)} sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")
    a = run_case("small-single-tile", 2, 65, 16)
    b = run_case("failing-shape-multi-tile", 8, 2049, 512)
    print()
    if a > 2.5e-2 or b > 2.5e-2:
        print("RESULT: kernel diverges from pure-torch ground truth (see dumps above).")
    else:
        print("RESULT: kernel matches pure-torch ground truth on both shapes.")


if __name__ == "__main__":
    main()