"""AWQ W4A16 modulation passthrough — convert nunchaku's TRT-LLM-style packed
AWQ qweight into comfy-kitchen's row-major (N, K//2) int8 packed uint4 layout.

Status: implemented. The kitchen + ComfyUI runtime side is in place
(TensorCoreAWQW4A16Layout + ``comfy_quant.format == "awq_w4a16"`` branch);
this file owns the conversion-time repack so a kitchen-native checkpoint can
ship modulation as int4 instead of being dequantized to bf16 plain Linear.

Format reference (nunchaku TRT-LLM AWQ)
---------------------------------------
qweight shape: ``(N // 4, K // 2)`` int32. Each int32 packs 8 uint4 weights
laid out as 4-N × 2-K interleave (kInterleave=4 along N). For
``qweight[a, b]`` the bit-to-(n, k) mapping is::

    bit position (in int32)  →  (n, k) in the unpacked (N, K) matrix
    0..3    → (a*4 + 0, b*2 + 0)        (nibble 0)
    4..7    → (a*4 + 1, b*2 + 0)        (nibble 1)
    8..11   → (a*4 + 2, b*2 + 0)        (nibble 2)
    12..15  → (a*4 + 3, b*2 + 0)        (nibble 3)
    16..19  → (a*4 + 0, b*2 + 1)        (nibble 4)
    20..23  → (a*4 + 1, b*2 + 1)        (nibble 5)
    24..27  → (a*4 + 2, b*2 + 1)        (nibble 6)
    28..31  → (a*4 + 3, b*2 + 1)        (nibble 7)

Cross-checked against the dequantize macro in
``nunchaku/src/kernels/awq/dequantize.cuh`` which extracts nibbles into 4
fp16 half2 lanes in the order [(n0,k0),(n0,k1)], [(n1,k0),(n1,k1)],
[(n2,k0),(n2,k1)], [(n3,k0),(n3,k1)] — exactly the layout above.

Zero-point convention (kitchen vs nunchaku)
-------------------------------------------
nunchaku's GEMV uses raw uint4 nibbles (0..15) directly: ``W = nibble * scale
+ scaled_zero``. The kitchen ``gemv_awq_w4a16`` op subtracts 8 to keep the
data range zero-centered: ``W = (nibble - 8) * scale + zero``. Both formulas
must agree, so when shipping nunchaku's stored zeros into the kitchen
checkpoint we shift by ``+8 * scale``::

    kitchen_zero = nunchaku_zero + 8 * nunchaku_scale

This is bit-exact for fp16/bf16 since it's a single FMA with stored values.
"""
from __future__ import annotations

import torch


_DEFAULT_GROUP_SIZE = 64


def unpack_nunchaku_awq_qweight(qweight_int32: torch.Tensor, n_orig: int) -> torch.Tensor:
    """nunchaku ``(N // 4, K // 2)`` int32 → dense ``(N, K)`` uint4 in int8.

    Inverts the 8-nibble bit packing AND the kInterleave=4 N-channel layout,
    returning a dense matrix where ``out[n, k]`` is the raw uint4 weight
    (range [0, 15]) at row ``n`` and column ``k``.
    """
    if qweight_int32.dim() != 2 or qweight_int32.dtype != torch.int32:
        raise ValueError(
            f"expected (N//4, K//2) int32 qweight, got "
            f"{tuple(qweight_int32.shape)} {qweight_int32.dtype}"
        )
    n_packed, k_half = qweight_int32.shape
    if n_packed * 4 != n_orig:
        raise ValueError(f"N//4={n_packed} doesn't match expected N//4 from N={n_orig}")
    K = k_half * 2
    N = n_orig

    # Bit-cast int32 to uint32 via int64 to avoid Python-side sign extension.
    q64 = qweight_int32.to(torch.int64) & 0xFFFFFFFF  # (N//4, K//2)

    # Extract 8 nibbles per int32. nibble[i] = bits (4i .. 4i+3).
    # Stack along last dim → (N//4, K//2, 8)
    nibbles = torch.stack([(q64 >> (i * 4)) & 0x0F for i in range(8)], dim=-1)

    # Reinterpret the 8 axis as (k_off=2, n_off=4) per the format reference above:
    #   nibble[i] with i = k_off * 4 + n_off  →  (a*4 + n_off, b*2 + k_off)
    # So we reshape (..., 8) → (..., 2, 4) where the trailing axes are (k_off, n_off).
    nibbles = nibbles.reshape(n_packed, k_half, 2, 4)

    # Move N axis to be (a, n_off) with a slowest, and K axis to be (b, k_off) with
    # b slowest, so the final flatten gives row-major (N, K).
    #   from (a=N//4, b=K//2, k_off=2, n_off=4)
    #   to   (a=N//4, n_off=4, b=K//2, k_off=2)
    dense = nibbles.permute(0, 3, 1, 2).contiguous().reshape(N, K)
    return dense.to(torch.int8)


def pack_kitchen_awq_qweight(dense_uint4: torch.Tensor) -> torch.Tensor:
    """Dense ``(N, K)`` uint4 (in int8 [0, 15]) → kitchen ``(N, K // 2)`` int8.

    Two uint4 nibbles per byte: bits 0..3 → column 2j, bits 4..7 → column 2j+1.
    Matches the unpacker in ``comfy_kitchen.tensor.awq_w4a16``.
    """
    if dense_uint4.dim() != 2 or dense_uint4.shape[-1] % 2 != 0:
        raise ValueError(f"expected (N, K=even), got {tuple(dense_uint4.shape)}")
    lo = dense_uint4[:, 0::2].to(torch.int32) & 0x0F
    hi = dense_uint4[:, 1::2].to(torch.int32) & 0x0F
    return ((lo | (hi << 4)) & 0xFF).to(torch.uint8).view(torch.int8)


def convert_modulation_awq(
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    wzeros: torch.Tensor,
    n_orig: int,
    group_size: int = _DEFAULT_GROUP_SIZE,
) -> dict[str, torch.Tensor]:
    """Convert one nunchaku AWQ modulation linear's tensors into the
    kitchen-native ``awq_w4a16`` checkpoint format.

    Inputs:
        qweight: ``(N // 4, K // 2)`` int32 packed (nunchaku TRT-LLM layout)
        wscales: ``(K // G, N)`` bf16/fp16
        wzeros:  ``(K // G, N)`` bf16/fp16, nunchaku's "scaled_zero"
                 (uses formula ``W = nibble * scale + zero``, so the stored
                 value is ``-true_zero_point * scale``)
        n_orig: logical N (out_features)
        group_size: K-axis quantization group size

    Returns dict with keys ``weight``, ``weight_scale``, ``weight_zero``
    ready to be written under the layer prefix with
    ``comfy_quant.format = "awq_w4a16"``.
    """
    dense = unpack_nunchaku_awq_qweight(qweight, n_orig=n_orig)
    weight = pack_kitchen_awq_qweight(dense)

    # Shift zero-point convention from nunchaku ((nibble) * scale + nz_zero)
    # to kitchen ((nibble - 8) * scale + kt_zero):
    #     W = nibble*scale + nz_zero = (nibble - 8)*scale + (nz_zero + 8*scale)
    #     ⇒ kt_zero = nz_zero + 8 * scale
    weight_zero = (wzeros + 8.0 * wscales).to(wzeros.dtype).contiguous()

    return {
        "weight":       weight,
        "weight_scale": wscales.contiguous(),
        "weight_zero":  weight_zero,
    }
