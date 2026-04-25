"""Tests for AWQ W4A16 modulation passthrough conversion.

Covers the round-trip pack→unpack invariant of `unpack_nunchaku_awq_qweight`,
the equivalence between nunchaku's dequant formula (`nibble * scale + zero`)
and the kitchen GEMV (`(nibble - 8) * scale + zero`) after the converter
applies `kitchen_zero = nunchaku_zero + 8 * scale`, and the full ComfyUI
MixedPrecisionOps.Linear dispatch with a synthetic AWQ checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/workspace/comfy-kitchen")
from awq_modulation import (
    unpack_nunchaku_awq_qweight,
    pack_kitchen_awq_qweight,
    convert_modulation_awq,
)


def _build_nunchaku_qweight(dense: torch.Tensor) -> torch.Tensor:
    """Forward direction of `unpack_nunchaku_awq_qweight`: pack a dense (N, K)
    uint4 (in int8 [0, 15]) into nunchaku's (N//4, K//2) int32 layout."""
    N, K = dense.shape
    out = torch.zeros(N // 4, K // 2, dtype=torch.int64)
    for n_off in range(4):
        for k_off in range(2):
            nib = dense[n_off::4, k_off::2].to(torch.int64) & 0x0F
            out |= nib << ((k_off * 4 + n_off) * 4)
    return (out & 0xFFFFFFFF).to(torch.int32)


# --- 1. Layout round-trip ---------------------------------------------------

@pytest.mark.parametrize("N,K", [(32, 64), (64, 128), (256, 1024), (4096, 256)])
def test_unpack_pack_roundtrip(N, K):
    """unpack(pack(W)) == W bit-exact for the (N, K) uint4 dense matrix."""
    torch.manual_seed(N * 31 + K)
    dense = torch.randint(0, 16, (N, K), dtype=torch.int8)
    qweight = _build_nunchaku_qweight(dense)
    recovered = unpack_nunchaku_awq_qweight(qweight, n_orig=N)
    assert torch.equal(recovered, dense)


def test_unpack_input_validation():
    """Bad shapes / dtypes raise ValueError."""
    with pytest.raises(ValueError):
        unpack_nunchaku_awq_qweight(torch.zeros(8, 16, dtype=torch.int8), n_orig=32)
    with pytest.raises(ValueError):
        unpack_nunchaku_awq_qweight(torch.zeros(8, 16, dtype=torch.int32), n_orig=99)


def test_kitchen_pack_unpack():
    """Kitchen's two-nibbles-per-byte layout round-trips via the kitchen
    eager unpacker (`_unpack_uint4_row_major`)."""
    from comfy_kitchen.backends.eager.awq import _unpack_uint4_row_major

    torch.manual_seed(0)
    dense = torch.randint(0, 16, (32, 64), dtype=torch.int8)
    packed = pack_kitchen_awq_qweight(dense)
    recovered = _unpack_uint4_row_major(packed)
    assert torch.equal(recovered, dense)


# --- 2. nunchaku formula vs kitchen formula equivalence ---------------------

def test_zero_shift_fp32_exact():
    """In fp32, the converter output produces bit-equivalent W to the nunchaku
    formula (no precision loss when scale/zero arithmetic stays fp32).

    Kitchen formula:  W_kt = (nibble - 8) * scale + (zero + 8 * scale)
    Nunchaku formula: W_nun = nibble * scale + zero
    These are algebraically identical; in fp32 the rounding is below 1 ULP.
    """
    import comfy_kitchen as ck

    torch.manual_seed(13)
    N, K, G = 32, 64, 64
    dense = torch.randint(0, 16, (N, K), dtype=torch.int8)
    qweight = _build_nunchaku_qweight(dense)
    wscales = torch.randn(K // G, N, dtype=torch.float32) * 0.1
    wzeros  = torch.randn(K // G, N, dtype=torch.float32) * 0.05

    W_nun = (dense.to(torch.float32).view(N, K // G, G)
             * wscales.t().unsqueeze(-1) + wzeros.t().unsqueeze(-1)).view(N, K)

    out = convert_modulation_awq(qweight, wscales, wzeros, n_orig=N, group_size=G)
    x = torch.randn(8, K, dtype=torch.float32)
    y_kt = ck.gemv_awq_w4a16(x, out["weight"], out["weight_scale"],
                              out["weight_zero"], group_size=G)
    y_ref = x @ W_nun.t()
    assert torch.allclose(y_kt, y_ref, atol=1e-4, rtol=1e-4), \
        f"max |kt - ref|={ (y_kt - y_ref).abs().max().item() }"


def test_zero_shift_bf16_within_precision():
    """In bf16, the converter output stays within the kernel's intrinsic
    precision floor — about 1% relative or 1 bf16 ULP of output magnitude.

    The error comes from `(nibble - 8) * scale` accumulating bf16 mantissa
    rounding over K terms, NOT from the converter's zero-shift math (path A
    bf16-add and path B fp32-add converge to the same noise level).
    """
    import comfy_kitchen as ck

    torch.manual_seed(17)
    N, K, G = 32, 64, 64
    dense = torch.randint(0, 16, (N, K), dtype=torch.int8)
    qweight = _build_nunchaku_qweight(dense)
    wscales = (torch.randn(K // G, N, dtype=torch.float32) * 0.1).bfloat16()
    wzeros  = (torch.randn(K // G, N, dtype=torch.float32) * 0.05).bfloat16()

    W_nun = (dense.to(torch.bfloat16).view(N, K // G, G)
             * wscales.t().unsqueeze(-1) + wzeros.t().unsqueeze(-1)).view(N, K)
    x = torch.randn(8, K, dtype=torch.bfloat16)
    y_ref = x @ W_nun.t()

    out = convert_modulation_awq(qweight, wscales, wzeros, n_orig=N, group_size=G)
    y_kt = ck.gemv_awq_w4a16(x, out["weight"], out["weight_scale"],
                              out["weight_zero"], group_size=G)
    err_ratio = (y_kt - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-9)
    assert err_ratio < 0.02, f"max-abs / max-magnitude {err_ratio:.4f} exceeds bf16 budget"


# --- 3. ComfyUI MixedPrecisionOps.Linear end-to-end -------------------------

def test_comfyui_linear_dispatch_e2e():
    """Synthetic AWQ tensors → ComfyUI MixedPrecisionOps.Linear._load_from_state_dict
    → F.linear → ck.gemv_awq_w4a16. Output stays within bf16 noise band of
    the nunchaku-formula reference."""
    import json
    sys.path.insert(0, "/workspace/ComfyUI")
    sys.path.insert(0, "/workspace/comfy-kitchen")
    import comfy.ops as comfy_ops
    import comfy_kitchen as ck  # noqa

    torch.manual_seed(23)
    N, K, G = 64, 128, 64
    dense = torch.randint(0, 16, (N, K), dtype=torch.int8)
    qweight = _build_nunchaku_qweight(dense)
    wscales = (torch.randn(K // G, N, dtype=torch.float32) * 0.1).bfloat16()
    wzeros  = (torch.randn(K // G, N, dtype=torch.float32) * 0.05).bfloat16()
    out = convert_modulation_awq(qweight, wscales, wzeros, n_orig=N, group_size=G)

    cq = json.dumps({"format": "awq_w4a16", "group_size": G}).encode()
    state = {
        "weight":       out["weight"],
        "weight_scale": out["weight_scale"],
        "weight_zero":  out["weight_zero"],
        "comfy_quant":  torch.tensor(list(cq), dtype=torch.uint8),
    }
    ops_cls = comfy_ops.mixed_precision_ops(
        compute_dtype=torch.bfloat16, full_precision_mm=False)
    linear = ops_cls.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cpu")
    linear._load_from_state_dict(
        {k: v for k, v in state.items()}, "", {}, False, [], [], [])

    assert linear.layout_type == "TensorCoreAWQW4A16Layout"

    x = torch.randn(8, K, dtype=torch.bfloat16)
    y_layer = linear(x)

    # Reference: nunchaku formula on the same tensors
    W_nun = (dense.to(torch.bfloat16).view(N, K // G, G)
             * wscales.t().unsqueeze(-1) + wzeros.t().unsqueeze(-1)).view(N, K)
    y_ref = x @ W_nun.t()

    err_ratio = (y_layer - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-9)
    assert err_ratio < 0.02, f"max-abs / max-magnitude {err_ratio:.4f} exceeds bf16 budget (ComfyUI Linear path)"
