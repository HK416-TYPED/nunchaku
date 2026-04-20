# kitchen-native converter (transitional)

Convert an existing **Qwen-Image-Edit** `svdquant_w4a4` checkpoint that was
produced by an older DeepCompressor revision (fused `to_qkv` / `add_qkv_proj`
attention, nunchaku tile-packed tensors) into the **comfy-kitchen-native**
layout that ComfyUI + comfy-kitchen consume directly:

- per-head `attn.to_q` / `attn.to_k` / `attn.to_v` and
  `attn.add_q_proj` / `attn.add_k_proj` / `attn.add_v_proj`
- natural row-major `weight`, `weight_scale`, `smooth_factor`, `proj_down`,
  `proj_up` (no MMA fragment tile packing)

The conversion is **layout-only** — no dequantize / requantize step is
performed, so no additional quantization noise is introduced.

## Deprecation

This tool is a **temporary bridge** for checkpoints that were quantized
before the upstream DeepCompressor fix landed. Once every new
Qwen-Image-Edit-2511 int4 checkpoint is produced by the patched
DeepCompressor
(`Yidhar/deepcompressor @ feat/qwen-image-edit-comfyui-native`), this
directory can be deleted — nothing else in nunchaku nor comfy-kitchen
depends on it.

## Usage

```bash
python -m nunchaku.tools.kitchen_native.convert \
  --raw-nunchaku /path/to/nunchaku_original.safetensors \
  --base-comfy   /path/to/comfy_base.safetensors \
  --output       /path/to/kitchen_native_output.safetensors
```

`--base-comfy` is used as a **structural scaffold** — its topology-level
metadata (config, comfy_quant meta per layer, non-quantized tensors) is
preserved; only the W4A4 attention/MLP tensors are rewritten from the raw
nunchaku checkpoint in kitchen-native layout.

## Testing

```bash
cd /workspace/nunchaku/tools/kitchen_native
python -m pytest test_interop.py -v
```

`test_interop.py` covers `pack ∘ unpack = identity` for each SVDQuant tensor
family (qweight / wscales / smooth_factor / proj_down / proj_up / bias).

A full **kernel-probe** parity test lives in
`/workspace/tests/probe_interop_unpackers.py` (nunchaku CUDA kernel as
oracle) — run it when you want to confirm unpacker semantics against real
nunchaku runtime.

## Files

| file | purpose |
|---|---|
| `interop.py` | pack / unpack routines for nunchaku's tile-packed tensors |
| `convert.py` | CLI entry point — patches a base comfy checkpoint |
| `test_interop.py` | pack ∘ unpack roundtrip pytest |
| `__init__.py` | module re-exports |
