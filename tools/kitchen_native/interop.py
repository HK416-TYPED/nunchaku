"""Lossless checkpoint interop for Nunchaku SVDQuant W4A4 tensors.

These helpers invert Nunchaku's tile-packed checkpoint layout and return the
natural row-major tensors consumed by comfy-kitchen's eager SVDQuant path.

The conversion is layout-only:
  - `qweight` stays int4; no dequantize/requantize step is performed
  - `wscales`, `smooth_factor`, `proj_down`, `proj_up` stay in their original
    floating dtype
"""

from __future__ import annotations

import torch

_INT4_BITS = 4
_INT4_REG_K = 32 // _INT4_BITS
_INT4_WARP_N = 128
_INT4_WARP_K = 256 // _INT4_BITS
_INT4_NUM_N_LANES = 8
_INT4_NUM_K_LANES = 4
_INT4_REG_N = 1
_INT4_N_PACK_SIZE = 16 // (_INT4_NUM_N_LANES * _INT4_REG_N)
_INT4_K_PACK_SIZE = _INT4_WARP_K // (_INT4_NUM_K_LANES * _INT4_REG_K)
_INT4_NUM_N_PACKS = _INT4_WARP_N // (_INT4_N_PACK_SIZE * _INT4_NUM_N_LANES * _INT4_REG_N)
_INT4_NUM_K_PACKS = _INT4_WARP_K // (_INT4_K_PACK_SIZE * _INT4_NUM_K_LANES * _INT4_REG_K)
_INT4_K_UNROLLS = 2

_SCALE_NUM_LANES = 32
_SCALE_PACK_SIZE = min(max(_INT4_WARP_N // _SCALE_NUM_LANES, 2), 8)
_SCALE_NUM_PACKS = _INT4_WARP_N // (_SCALE_PACK_SIZE * min(_SCALE_NUM_LANES, _INT4_WARP_N // _SCALE_PACK_SIZE))
_SCALE_NUM_VALID_LANES = min(_SCALE_NUM_LANES, _INT4_WARP_N // _SCALE_PACK_SIZE)

_LOWRANK_NUM_N_LANES = 8
_LOWRANK_NUM_K_LANES = 4
_LOWRANK_LANE_N = 1
_LOWRANK_LANE_K = 2
_LOWRANK_N_PACK_SIZE = 2
_LOWRANK_K_PACK_SIZE = 2
_LOWRANK_PACK_N = _LOWRANK_N_PACK_SIZE * _LOWRANK_NUM_N_LANES * _LOWRANK_LANE_N
_LOWRANK_PACK_K = _LOWRANK_K_PACK_SIZE * _LOWRANK_NUM_K_LANES * _LOWRANK_LANE_K


def pack_int4_row_major(values: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values into kitchen's row-major `(N, K//2)` layout."""
    if values.shape[-1] % 2 != 0:
        raise ValueError(f"last dim must be even, got {values.shape[-1]}")
    lo = values[..., 0::2].to(torch.int32) & 0x0F
    hi = values[..., 1::2].to(torch.int32) & 0x0F
    return (lo | (hi << 4)).to(torch.int8)


def unpack_nunchaku_svdquant_qweight_to_dense_int4(packed: torch.Tensor) -> torch.Tensor:
    """Decode Nunchaku's tile-packed `qweight` into dense signed int4 values.

    Returns an `(N, K)` tensor with dtype `torch.int8` and value range `[-8, 7]`.
    """
    if packed.dtype != torch.int8:
        raise TypeError(f"expected int8 packed qweight, got {packed.dtype}")

    n = packed.shape[0]
    k = packed.shape[1] * 2
    if n % _INT4_WARP_N != 0:
        raise ValueError(f"N={n} is not divisible by {_INT4_WARP_N}")
    if k % (_INT4_WARP_K * _INT4_K_UNROLLS) != 0:
        raise ValueError(f"K={k} is not divisible by {_INT4_WARP_K * _INT4_K_UNROLLS}")

    n_tiles = n // _INT4_WARP_N
    k_tiles = k // _INT4_WARP_K

    words = packed.contiguous().view(torch.int32)
    words = words.view(
        n_tiles,
        k_tiles,
        _INT4_NUM_K_PACKS,
        _INT4_NUM_N_PACKS,
        _INT4_NUM_N_LANES,
        _INT4_NUM_K_LANES,
        _INT4_N_PACK_SIZE,
        _INT4_K_PACK_SIZE,
        _INT4_REG_N,
    )

    shift = torch.arange(0, 32, _INT4_BITS, dtype=torch.int32, device=packed.device)
    dense = torch.bitwise_right_shift(words.unsqueeze(-1), shift)
    dense = dense.bitwise_and(0x0F)
    dense = dense.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).contiguous()
    dense = dense.view(n, k)
    dense = torch.where(dense >= 8, dense - 16, dense)
    return dense.to(torch.int8)


def convert_nunchaku_svdquant_qweight_to_kitchen(packed: torch.Tensor) -> torch.Tensor:
    """Convert Nunchaku `qweight` directly into kitchen's row-major packed int4 layout."""
    dense = unpack_nunchaku_svdquant_qweight_to_dense_int4(packed)
    return pack_int4_row_major(dense)


def _unpack_packed_scales_to_natural(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of Nunchaku's `pack_wscales` for a `(groups, N)` checkpoint tensor."""
    if packed.dim() != 2:
        raise ValueError(f"expected 2D packed scales, got shape {tuple(packed.shape)}")

    groups, n = packed.shape
    if n % _INT4_WARP_N != 0:
        raise ValueError(f"N={n} is not divisible by {_INT4_WARP_N}")

    view = packed.reshape(
        n // _INT4_WARP_N,
        groups,
        _SCALE_NUM_PACKS,
        _SCALE_NUM_VALID_LANES // 4,
        4,
        _SCALE_PACK_SIZE // 2,
        2,
    )
    view = view.permute(0, 2, 3, 5, 4, 6, 1).contiguous()
    natural_t = view.view(n, groups)
    return natural_t.t().contiguous()


def unpack_nunchaku_svdquant_wscales(packed: torch.Tensor) -> torch.Tensor:
    """Decode tile-packed `wscales` into kitchen's natural `(K//G, N)` layout."""
    return _unpack_packed_scales_to_natural(packed)


def unpack_nunchaku_svdquant_smooth_factor(packed: torch.Tensor) -> torch.Tensor:
    """Decode tile-packed `smooth_factor` into natural `(K,)` channel order."""
    if packed.dim() != 1:
        raise ValueError(f"expected 1D smooth_factor, got shape {tuple(packed.shape)}")
    n = packed.numel()
    if n % _INT4_WARP_N != 0:
        raise ValueError(f"K={n} is not divisible by {_INT4_WARP_N}")

    unpacked = packed.reshape(
        n // _INT4_WARP_N,
        _SCALE_NUM_PACKS,
        _SCALE_NUM_VALID_LANES // 4,
        4,
        _SCALE_PACK_SIZE // 2,
        2,
    )
    unpacked = unpacked.permute(0, 1, 2, 4, 3, 5).contiguous()
    return unpacked.reshape(n)


def unpack_nunchaku_svdquant_bias(packed: torch.Tensor) -> torch.Tensor:
    """Decode tile-packed `bias` into natural `(N,)` channel order."""
    return unpack_nunchaku_svdquant_smooth_factor(packed)


def _unpack_lowrank_weight(weight: torch.Tensor, *, down: bool) -> torch.Tensor:
    """Inverse of Nunchaku's packed low-rank storage."""
    if weight.dim() != 2:
        raise ValueError(f"expected 2D packed low-rank weight, got shape {tuple(weight.shape)}")

    c, r = weight.shape
    if c % _LOWRANK_PACK_K != 0:
        raise ValueError(f"packed dim0={c} is not divisible by {_LOWRANK_PACK_K}")
    if r % _LOWRANK_PACK_N != 0:
        raise ValueError(f"packed dim1={r} is not divisible by {_LOWRANK_PACK_N}")

    if down:
        r_frags = r // _LOWRANK_PACK_N
        c_frags = c // _LOWRANK_PACK_K
    else:
        c_frags = c // _LOWRANK_PACK_N
        r_frags = r // _LOWRANK_PACK_K

    unpacked = weight.view(
        c_frags,
        r_frags,
        _LOWRANK_NUM_N_LANES,
        _LOWRANK_NUM_K_LANES,
        _LOWRANK_N_PACK_SIZE,
        _LOWRANK_K_PACK_SIZE,
        _LOWRANK_LANE_K,
    )
    unpacked = unpacked.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    unpacked = unpacked.view(c_frags, r_frags, _LOWRANK_PACK_N, _LOWRANK_PACK_K)

    if down:
        return unpacked.permute(1, 2, 0, 3).contiguous().view(r, c)
    return unpacked.permute(0, 2, 1, 3).contiguous().view(c, r)


def unpack_nunchaku_svdquant_proj_down(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed `proj_down` into eager's natural `(K, R)` layout."""
    # Nunchaku packs the low-rank down branch from its standard Linear weight
    # layout `(R, K)`. Eager consumes the semantic projection matrix `(K, R)`.
    return _unpack_lowrank_weight(packed, down=True).t().contiguous()


def unpack_nunchaku_svdquant_proj_up(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed `proj_up` into eager's natural `(N, R)` layout."""
    return _unpack_lowrank_weight(packed, down=False)


def convert_nunchaku_svdquant_params(
    *,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    smooth_factor: torch.Tensor,
    proj_down: torch.Tensor,
    proj_up: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Convert a packed Nunchaku SVDQuant parameter set to eager-ready tensors."""
    converted = {
        "weight": convert_nunchaku_svdquant_qweight_to_kitchen(qweight),
        "weight_scale": unpack_nunchaku_svdquant_wscales(wscales),
        "smooth_factor": unpack_nunchaku_svdquant_smooth_factor(smooth_factor),
        "proj_down": unpack_nunchaku_svdquant_proj_down(proj_down),
        "proj_up": unpack_nunchaku_svdquant_proj_up(proj_up),
    }
    if bias is not None:
        converted["bias"] = unpack_nunchaku_svdquant_bias(bias)
    return converted


def split_natural_svdquant_params(
    params: dict[str, torch.Tensor],
    out_features: tuple[int, ...],
) -> list[dict[str, torch.Tensor]]:
    """Split eager-ready SVDQuant tensors along the output feature axis.

    This is a layout-only checkpoint transform for fused-QKV style projections
    once they have already been converted into kitchen's natural semantic
    layout. No dequantize/requantize step is performed.

    `smooth_factor` and `proj_down` live on the input-feature side, so they are
    duplicated into each shard. `weight`, `weight_scale`, `proj_up`, and
    optional `bias` are sliced along the output dimension.
    """
    weight = params["weight"]
    weight_scale = params["weight_scale"]
    smooth_factor = params["smooth_factor"]
    proj_down = params["proj_down"]
    proj_up = params["proj_up"]
    bias = params.get("bias")

    total_out = sum(out_features)
    if weight.dim() != 2:
        raise ValueError(f"expected 2D weight, got shape {tuple(weight.shape)}")
    if weight.shape[0] != total_out:
        raise ValueError(f"weight rows {weight.shape[0]} != requested split total {total_out}")
    if weight_scale.dim() != 2 or weight_scale.shape[1] != total_out:
        raise ValueError(f"weight_scale shape {tuple(weight_scale.shape)} incompatible with total_out={total_out}")
    if proj_up.shape[0] != total_out:
        raise ValueError(f"proj_up rows {proj_up.shape[0]} != requested split total {total_out}")
    if bias is not None and bias.shape[0] != total_out:
        raise ValueError(f"bias rows {bias.shape[0]} != requested split total {total_out}")

    shards: list[dict[str, torch.Tensor]] = []
    start = 0
    for size in out_features:
        end = start + size
        shard = {
            "weight": weight[start:end].contiguous(),
            "weight_scale": weight_scale[:, start:end].contiguous(),
            "smooth_factor": smooth_factor.clone(),
            "proj_down": proj_down.clone(),
            "proj_up": proj_up[start:end].contiguous(),
        }
        if bias is not None:
            shard["bias"] = bias[start:end].contiguous()
        shards.append(shard)
        start = end
    return shards
