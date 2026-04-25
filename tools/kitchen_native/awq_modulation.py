"""AWQ W4A16 modulation passthrough — convert nunchaku's TRT-LLM-style packed
AWQ qweight into comfy-kitchen's row-major (N, K//2) int8 packed uint4 layout.

Status: NotImplementedError stub. The kitchen + ComfyUI runtime side is in
place (TensorCoreAWQW4A16Layout + comfy_quant.format == "awq_w4a16" branch);
this file owns the conversion-time repack so a kitchen-native checkpoint can
ship modulation as int4 instead of being dequantized to bf16 plain Linear.

Why this is non-trivial
-----------------------
Nunchaku stores AWQ qweight as ``(N // 4, K // 2)`` int32, where each int32
packs 8 uint4 weights laid out as 4 along N × 2 along K, in TRT-LLM's
``kInterleave = 4`` channel-permuted format (see
``nunchaku/src/kernels/awq/gemv_awq.cu`` + ``dequantize.cuh`` — modified from
TensorRT-LLM's ``weightOnlyBatchedGemv``). The kitchen eager kernel
(``comfy_kitchen.gemv_awq_w4a16``) expects ``(N, K//2)`` int8 with two uint4
values per byte (low nibble = even col), no channel permutation.

Translating between the two requires:
1. unpack 8 uint4 / int32 with the TRT-LLM N × K stride pattern
2. invert the kInterleave=4 channel permutation along N
3. repack the resulting (N, K) uint4 dense tensor into kitchen's
   (N, K // 2) int8 row-major

The wscales / wzeros tensors are already in the kitchen-compatible
``(K // G, N)`` shape with bf16 dtype — passthrough as-is.

Reference
---------
- nunchaku: ``src/kernels/awq/gemv_awq.cu`` + ``dequantize.cuh``
- TensorRT-LLM: ``cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv``
- AWQ paper: Lin et al. 2023, Activation-aware Weight Quantization for LLM
  Compression and Acceleration
"""
from __future__ import annotations

import torch


_DEFAULT_GROUP_SIZE = 64
_KINTERLEAVE = 4  # TRT-LLM channel permutation stride


def unpack_nunchaku_awq_qweight(qweight_int32: torch.Tensor, n_orig: int) -> torch.Tensor:
    """nunchaku ``(N // 4, K // 2)`` int32 -> dense ``(N, K)`` uint4 in int8.

    Inverts the 4-N × 2-K bit packing AND the kInterleave=4 N-channel
    permutation that TensorRT-LLM's batched GEMV imposes for vectorized
    dequant.
    """
    raise NotImplementedError(
        "AWQ qweight unpack from nunchaku TRT-LLM layout is not implemented. "
        "See module docstring; needs the kInterleave=4 inverse permutation + "
        "8-int4-per-int32 unpack matching ``dequantize.cuh``."
    )


def pack_kitchen_awq_qweight(dense_int4: torch.Tensor) -> torch.Tensor:
    """Dense ``(N, K)`` uint4 (in int8 [0,15]) -> kitchen ``(N, K // 2)`` int8.

    Two uint4 nibbles per byte: bits 0..3 -> column 2j, bits 4..7 -> col 2j+1.
    This matches the unpacker in ``comfy_kitchen.tensor.awq_w4a16``.
    """
    if dense_int4.dim() != 2 or dense_int4.shape[-1] % 2 != 0:
        raise ValueError(f"expected (N, K=even), got {tuple(dense_int4.shape)}")
    lo = dense_int4[:, 0::2].to(torch.int32) & 0x0F
    hi = dense_int4[:, 1::2].to(torch.int32) & 0x0F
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
        wzeros:  ``(K // G, N)`` bf16/fp16
        n_orig: logical N (out_features) — packed shape is ``(N//4, K//2)``
        group_size: K-axis quantization group size

    Returns:
        ``{weight: (N, K//2) int8, weight_scale: wscales, weight_zero: wzeros}``
        ready to be written under the layer prefix with
        ``comfy_quant.format = "awq_w4a16"``.
    """
    dense = unpack_nunchaku_awq_qweight(qweight, n_orig=n_orig)
    return {
        "weight": pack_kitchen_awq_qweight(dense),
        "weight_scale": wscales.contiguous(),
        "weight_zero": wzeros.contiguous(),
    }
