"""Offline converter: nunchaku SVDQuant checkpoint -> comfy-kitchen-native layout.

Keeps the existing ComfyUI-side topology and metadata from a base checkpoint
but replaces each SVDQuant W4A4 layer's tensors with a layout-only conversion
from the original nunchaku checkpoint:

  qweight      -> kitchen row-major packed int4 `weight`
  wscales      -> natural row-major `weight_scale`
  smooth_factor/proj_down/proj_up -> natural eager layout

For Qwen Image Edit attention, the canonical output is the native ComfyUI
split-QKV topology:
  - `attn.to_qkv`      -> `attn.to_q` / `attn.to_k` / `attn.to_v`
  - `attn.add_qkv_proj` -> `attn.add_q_proj` / `attn.add_k_proj` / `attn.add_v_proj`

No dequantize/requantize step is performed.

Usage:
  python -m nunchaku.tools.kitchen_native.convert \
    --raw-nunchaku /path/to/nunchaku.safetensors \
    --base-comfy   /path/to/comfy_base.safetensors \
    --output       /path/to/kitchen_native.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

try:
    from .interop import convert_nunchaku_svdquant_params, split_natural_svdquant_params
except ImportError:
    from interop import convert_nunchaku_svdquant_params, split_natural_svdquant_params

_RAW_SUFFIXES = ("qweight", "wscales", "smooth_factor", "proj_down", "proj_up")
_BASE_SUFFIXES = ("weight", "weight_scale", "smooth_factor", "proj_down", "proj_up", "comfy_quant")
_QKV_SPLIT_TARGETS = {
    "attn.to_qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "attn.add_qkv_proj": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
}

# Layers whose input comes from GELU+shift (nunchaku's NunchakuFeedForward pattern).
# Mirrors /workspace/nunchaku/nunchaku/models/attention.py:99 which unconditionally
# sets act_unsigned=True for the second linear in every FeedForward block.
_ACT_UNSIGNED_SUFFIXES = (".img_mlp.net.2", ".txt_mlp.net.2", ".ff.net.2")


def _is_act_unsigned_layer(prefix: str) -> bool:
    return any(prefix.endswith(suffix) for suffix in _ACT_UNSIGNED_SUFFIXES)


def _update_comfy_quant(comfy_quant: "torch.Tensor | None", act_unsigned: bool) -> "torch.Tensor":
    """Merge act_unsigned into the comfy_quant JSON blob. Creates a blob if absent."""
    if comfy_quant is None:
        conf = {"format": "svdquant_w4a4"}
    else:
        conf = json.loads(bytes(comfy_quant.tolist()).decode("utf-8"))
    if act_unsigned:
        conf["act_unsigned"] = True
    elif "act_unsigned" in conf:
        # Explicitly drop stale flag on layers that are not act_unsigned.
        conf.pop("act_unsigned")
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def _prefixes(keys: list[str], suffixes: tuple[str, ...]) -> set[str]:
    wanted = set(keys)
    out = set()
    for key in keys:
        prefix, _, _ = key.rpartition(".")
        if prefix and all(f"{prefix}.{suffix}" in wanted for suffix in suffixes):
            out.add(prefix)
    return out


def _drop_prefix_tensors(out: dict[str, object], prefix: str) -> None:
    for key in [key for key in out if key.startswith(f"{prefix}.")]:
        out.pop(key)


def _qkv_split_prefixes(prefix: str) -> tuple[str, str, str] | None:
    for suffix, targets in _QKV_SPLIT_TARGETS.items():
        if prefix.endswith(suffix):
            stem = prefix[: -len(suffix)]
            return tuple(f"{stem}{target}" for target in targets)
    return None


def _write_svdquant_prefix(
    out: dict[str, object],
    *,
    prefix: str,
    params: dict[str, object],
    comfy_quant: object | None,
) -> None:
    out[f"{prefix}.weight"] = params["weight"].cpu()
    out[f"{prefix}.weight_scale"] = params["weight_scale"].cpu()
    out[f"{prefix}.smooth_factor"] = params["smooth_factor"].cpu()
    out[f"{prefix}.proj_down"] = params["proj_down"].cpu()
    out[f"{prefix}.proj_up"] = params["proj_up"].cpu()
    if "bias" in params:
        out[f"{prefix}.bias"] = params["bias"].cpu()
    # Persist act_unsigned flag for post-GELU MLP fc2 layers so the ComfyUI
    # loader no longer needs its layer-name fallback (comfy/ops.py:1012).
    out[f"{prefix}.comfy_quant"] = _update_comfy_quant(
        comfy_quant, act_unsigned=_is_act_unsigned_layer(prefix),
    )


def _equal_qkv_split_sizes(total_out: int) -> tuple[int, int, int]:
    if total_out % 3 != 0:
        raise ValueError(f"expected fused qkv out_features divisible by 3, got {total_out}")
    chunk = total_out // 3
    return (chunk, chunk, chunk)


def patch_checkpoint(raw_nunchaku: Path, base_comfy: Path, output: Path) -> int:
    print(f"raw checkpoint   : {raw_nunchaku}")
    print(f"base checkpoint  : {base_comfy}")
    print(f"output checkpoint: {output}")

    with safe_open(base_comfy, framework="pt", device="cpu") as base_reader:
        base_meta = base_reader.metadata() or {}
        base_keys = list(base_reader.keys())
        out = {}
        total_base = len(base_keys)
        for idx, key in enumerate(base_keys, start=1):
            out[key] = base_reader.get_tensor(key)
            if idx % 500 == 0 or idx == total_base:
                print(f"loaded base tensors: {idx}/{total_base}")

    with safe_open(raw_nunchaku, framework="pt", device="cpu") as raw_reader:
        raw_keys = list(raw_reader.keys())
        raw_prefixes = _prefixes(raw_keys, _RAW_SUFFIXES)
        base_prefixes = sorted(_prefixes(base_keys, _BASE_SUFFIXES))
        base_prefix_set = set(base_prefixes)

        patched = 0
        split_emitted = 0
        total_prefixes = len(raw_prefixes)
        for idx, prefix in enumerate(sorted(raw_prefixes), start=1):
            split_prefixes = _qkv_split_prefixes(prefix)
            if split_prefixes is None and prefix not in base_prefix_set:
                continue

            converted = convert_nunchaku_svdquant_params(
                qweight=raw_reader.get_tensor(f"{prefix}.qweight"),
                wscales=raw_reader.get_tensor(f"{prefix}.wscales"),
                smooth_factor=raw_reader.get_tensor(f"{prefix}.smooth_factor"),
                proj_down=raw_reader.get_tensor(f"{prefix}.proj_down"),
                proj_up=raw_reader.get_tensor(f"{prefix}.proj_up"),
                bias=raw_reader.get_tensor(f"{prefix}.bias") if f"{prefix}.bias" in raw_keys else None,
            )
            comfy_quant = out.get(f"{prefix}.comfy_quant")

            if split_prefixes is None:
                _write_svdquant_prefix(out, prefix=prefix, params=converted, comfy_quant=comfy_quant)
            else:
                _drop_prefix_tensors(out, prefix)
                for split_prefix in split_prefixes:
                    _drop_prefix_tensors(out, split_prefix)
                split_params = split_natural_svdquant_params(
                    converted,
                    _equal_qkv_split_sizes(converted["weight"].shape[0]),
                )
                for split_prefix, split_param in zip(split_prefixes, split_params, strict=True):
                    _write_svdquant_prefix(out, prefix=split_prefix, params=split_param, comfy_quant=comfy_quant)
                split_emitted += len(split_prefixes)
            patched += 1
            if patched % 25 == 0 or idx == total_prefixes:
                print(
                    f"patched SVDQuant layers: {patched} "
                    f"(split projections emitted: {split_emitted}, scanned {idx}/{total_prefixes})"
                )

    new_meta = dict(base_meta)
    existing = new_meta.get("comfy_converter", "")
    suffix = "comfy-kitchen qwen-edit kitchen-native split-qkv v2"
    new_meta["comfy_converter"] = f"{existing} + {suffix}" if existing else suffix
    new_meta["source_nunchaku"] = raw_nunchaku.name
    new_meta["source_base_comfy"] = base_comfy.name
    new_meta["svdquant_storage_layout"] = "kitchen-native-natural-v1"
    new_meta["checkpoint_policy"] = "single-kitchen-native-checkpoint"
    new_meta["qwen_attention_layout"] = "split-qkv-native"

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(output), metadata=new_meta)
    print(f"patched {patched} SVDQuant layers")
    print(f"emitted {split_emitted} split-QKV projections")
    print(f"wrote {output} ({output.stat().st_size / 1e9:.2f} GB)")
    return patched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-nunchaku", required=True, type=Path)
    parser.add_argument("--base-comfy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    print("converter: kitchen-native qwen-image-edit")
    if not args.raw_nunchaku.is_file():
        raise FileNotFoundError(args.raw_nunchaku)
    if not args.base_comfy.is_file():
        raise FileNotFoundError(args.base_comfy)

    patch_checkpoint(args.raw_nunchaku, args.base_comfy, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
