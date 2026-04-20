"""Offline converter: nunchaku SVDQuant checkpoint -> comfy-kitchen-native layout.

Maps nunchaku's tile-packed (MMA fragment) on-disk tensors to the natural
row-major tensors consumed by `comfy_kitchen`'s eager and future CUDA backends,
and splits fused-QKV attention projections into per-head `to_q/to_k/to_v` +
`add_q_proj/add_k_proj/add_v_proj`.

This is a *transitional* tool. The upstream quantizer (deepcompressor) will be
patched to emit this layout directly; once that lands, this converter becomes
dead code.
"""

from .interop import (
    convert_nunchaku_svdquant_params,
    convert_nunchaku_svdquant_qweight_to_kitchen,
    pack_int4_row_major,
    split_natural_svdquant_params,
    unpack_nunchaku_svdquant_bias,
    unpack_nunchaku_svdquant_proj_down,
    unpack_nunchaku_svdquant_proj_up,
    unpack_nunchaku_svdquant_qweight_to_dense_int4,
    unpack_nunchaku_svdquant_smooth_factor,
    unpack_nunchaku_svdquant_wscales,
)

__all__ = [
    "convert_nunchaku_svdquant_params",
    "convert_nunchaku_svdquant_qweight_to_kitchen",
    "pack_int4_row_major",
    "split_natural_svdquant_params",
    "unpack_nunchaku_svdquant_bias",
    "unpack_nunchaku_svdquant_proj_down",
    "unpack_nunchaku_svdquant_proj_up",
    "unpack_nunchaku_svdquant_qweight_to_dense_int4",
    "unpack_nunchaku_svdquant_smooth_factor",
    "unpack_nunchaku_svdquant_wscales",
]
