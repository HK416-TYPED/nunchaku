from __future__ import annotations

import torch

from interop import (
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

_LOWRANK_NUM_N_LANES = 8
_LOWRANK_NUM_K_LANES = 4
_LOWRANK_LANE_N = 1
_LOWRANK_LANE_K = 2
_LOWRANK_N_PACK_SIZE = 2
_LOWRANK_K_PACK_SIZE = 2
_LOWRANK_PACK_N = _LOWRANK_N_PACK_SIZE * _LOWRANK_NUM_N_LANES * _LOWRANK_LANE_N
_LOWRANK_PACK_K = _LOWRANK_K_PACK_SIZE * _LOWRANK_NUM_K_LANES * _LOWRANK_LANE_K


def _pack_nunchaku_qweight(weight: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    assert n % _INT4_WARP_N == 0
    assert k % (_INT4_WARP_K * _INT4_K_UNROLLS) == 0

    n_tiles = n // _INT4_WARP_N
    k_tiles = k // _INT4_WARP_K

    packed = weight.to(torch.int32).reshape(
        n_tiles,
        _INT4_NUM_N_PACKS,
        _INT4_N_PACK_SIZE,
        _INT4_NUM_N_LANES,
        _INT4_REG_N,
        k_tiles,
        _INT4_NUM_K_PACKS,
        _INT4_K_PACK_SIZE,
        _INT4_NUM_K_LANES,
        _INT4_REG_K,
    )
    packed = packed.permute(0, 5, 6, 1, 3, 8, 2, 7, 4, 9).contiguous()
    packed = packed.bitwise_and(0x0F)
    shift = torch.arange(0, 32, _INT4_BITS, dtype=torch.int32, device=packed.device)
    packed = packed.bitwise_left_shift(shift)
    packed = packed.sum(dim=-1, dtype=torch.int32)
    return packed.view(torch.int8).view(n, -1)


def _pack_nunchaku_wscales(scale: torch.Tensor) -> torch.Tensor:
    groups, n = scale.shape
    s_pack_size = min(max(_INT4_WARP_N // 32, 2), 8)
    num_s_lanes = min(32, _INT4_WARP_N // s_pack_size)
    num_s_packs = _INT4_WARP_N // (s_pack_size * num_s_lanes)

    packed = scale.t().reshape(
        n // _INT4_WARP_N,
        num_s_packs,
        num_s_lanes // 4,
        s_pack_size // 2,
        4,
        2,
        groups,
    )
    packed = packed.permute(0, 6, 1, 2, 4, 3, 5).contiguous()
    return packed.view(groups, n)


def _pack_nunchaku_smooth(smooth: torch.Tensor) -> torch.Tensor:
    n = smooth.numel()
    s_pack_size = min(max(_INT4_WARP_N // 32, 2), 8)
    num_s_lanes = min(32, _INT4_WARP_N // s_pack_size)
    num_s_packs = _INT4_WARP_N // (s_pack_size * num_s_lanes)

    packed = smooth.reshape(
        n // _INT4_WARP_N,
        num_s_packs,
        num_s_lanes // 4,
        s_pack_size // 2,
        4,
        2,
    )
    packed = packed.permute(0, 1, 2, 4, 3, 5).contiguous()
    return packed.reshape(-1)


def _pack_nunchaku_lowrank(weight: torch.Tensor, *, down: bool) -> torch.Tensor:
    if down:
        packed_input = weight.t().contiguous()
        r, c = packed_input.shape
        r_frags = r // _LOWRANK_PACK_N
        c_frags = c // _LOWRANK_PACK_K
        packed = packed_input.view(r_frags, _LOWRANK_PACK_N, c_frags, _LOWRANK_PACK_K).permute(2, 0, 1, 3)
    else:
        packed_input = weight
        c, r = packed_input.shape
        c_frags = c // _LOWRANK_PACK_N
        r_frags = r // _LOWRANK_PACK_K
        packed = packed_input.view(c_frags, _LOWRANK_PACK_N, r_frags, _LOWRANK_PACK_K).permute(0, 2, 1, 3)

    packed = packed.reshape(
        c_frags,
        r_frags,
        _LOWRANK_N_PACK_SIZE,
        _LOWRANK_NUM_N_LANES,
        _LOWRANK_K_PACK_SIZE,
        _LOWRANK_NUM_K_LANES,
        _LOWRANK_LANE_K,
    )
    packed = packed.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
    return packed.view(c, r)


def test_qweight_roundtrip_matches_kitchen_row_major():
    weight = torch.randint(-8, 8, (256, 256), dtype=torch.int8)
    packed = _pack_nunchaku_qweight(weight)

    dense = unpack_nunchaku_svdquant_qweight_to_dense_int4(packed)
    kitchen = convert_nunchaku_svdquant_qweight_to_kitchen(packed)

    assert torch.equal(dense, weight)
    assert torch.equal(kitchen, pack_int4_row_major(weight))


def test_wscales_roundtrip():
    wscales = torch.randn(17, 384, dtype=torch.bfloat16)
    packed = _pack_nunchaku_wscales(wscales)
    unpacked = unpack_nunchaku_svdquant_wscales(packed)
    assert torch.equal(unpacked, wscales)


def test_smooth_factor_roundtrip():
    smooth = torch.randn(384, dtype=torch.bfloat16)
    packed = _pack_nunchaku_smooth(smooth)
    unpacked = unpack_nunchaku_svdquant_smooth_factor(packed)
    assert torch.equal(unpacked, smooth)


def test_bias_roundtrip():
    bias = torch.randn(384, dtype=torch.bfloat16)
    packed = _pack_nunchaku_smooth(bias)
    unpacked = unpack_nunchaku_svdquant_bias(packed)
    assert torch.equal(unpacked, bias)


def test_proj_down_roundtrip():
    proj_down = torch.randn(256, 32, dtype=torch.bfloat16)
    packed = _pack_nunchaku_lowrank(proj_down, down=True)
    unpacked = unpack_nunchaku_svdquant_proj_down(packed)
    assert torch.equal(unpacked, proj_down)


def test_proj_up_roundtrip():
    proj_up = torch.randn(384, 32, dtype=torch.bfloat16)
    packed = _pack_nunchaku_lowrank(proj_up, down=False)
    unpacked = unpack_nunchaku_svdquant_proj_up(packed)
    assert torch.equal(unpacked, proj_up)


def test_split_natural_svdquant_params_qkv():
    params = {
        "weight": torch.randint(-128, 127, (384, 128), dtype=torch.int8),
        "weight_scale": torch.randn(2, 384, dtype=torch.bfloat16),
        "smooth_factor": torch.randn(256, dtype=torch.bfloat16),
        "proj_down": torch.randn(256, 32, dtype=torch.bfloat16),
        "proj_up": torch.randn(384, 32, dtype=torch.bfloat16),
        "bias": torch.randn(384, dtype=torch.bfloat16),
    }

    shards = split_natural_svdquant_params(params, (128, 128, 128))

    assert len(shards) == 3
    assert torch.equal(torch.cat([shard["weight"] for shard in shards], dim=0), params["weight"])
    assert torch.equal(torch.cat([shard["weight_scale"] for shard in shards], dim=1), params["weight_scale"])
    assert torch.equal(torch.cat([shard["proj_up"] for shard in shards], dim=0), params["proj_up"])
    assert torch.equal(torch.cat([shard["bias"] for shard in shards], dim=0), params["bias"])
    for shard in shards:
        assert torch.equal(shard["smooth_factor"], params["smooth_factor"])
        assert torch.equal(shard["proj_down"], params["proj_down"])
