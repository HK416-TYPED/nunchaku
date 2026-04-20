"""Converter act_unsigned metadata unit test.

Validates that the kitchen-native converter (convert.py) correctly injects
act_unsigned=True into comfy_quant JSON for post-GELU fc2 layers, matching
nunchaku's NunchakuFeedForward contract (attention.py:99).
"""
from __future__ import annotations

import json

from convert import _is_act_unsigned_layer, _update_comfy_quant


_ACT_UNSIGNED_CASES = [
    # (prefix, expected_act_unsigned)
    ("transformer_blocks.0.attn.to_q",                  False),
    ("transformer_blocks.0.attn.to_k",                  False),
    ("transformer_blocks.0.attn.to_v",                  False),
    ("transformer_blocks.0.attn.add_q_proj",            False),
    ("transformer_blocks.0.attn.to_out.0",              False),
    ("transformer_blocks.0.img_mlp.net.0.proj",         False),   # fc1
    ("transformer_blocks.0.img_mlp.net.2",              True),    # fc2 ✓
    ("transformer_blocks.0.txt_mlp.net.0.proj",         False),   # fc1
    ("transformer_blocks.0.txt_mlp.net.2",              True),    # fc2 ✓
    ("transformer_blocks.59.img_mlp.net.2",             True),    # last block fc2
    ("transformer_blocks.0.ff.net.2",                   True),    # Flux-style
]


def test_layer_name_predicate():
    for prefix, expected in _ACT_UNSIGNED_CASES:
        got = _is_act_unsigned_layer(prefix)
        assert got == expected, f"{prefix}: predicate got {got}, expected {expected}"


def test_json_blob_round_trip():
    for prefix, expected in _ACT_UNSIGNED_CASES:
        blob = _update_comfy_quant(None, act_unsigned=expected)
        conf = json.loads(bytes(blob.tolist()).decode("utf-8"))
        assert conf.get("format") == "svdquant_w4a4"
        assert conf.get("act_unsigned", False) == expected, (
            f"{prefix}: JSON act_unsigned={conf.get('act_unsigned', False)}, expected={expected}"
        )


def test_preserves_existing_blob_fields():
    """Updating an existing blob must preserve pre-existing keys beyond act_unsigned."""
    import torch
    existing_conf = {"format": "svdquant_w4a4", "full_precision_matrix_mult": True}
    blob = torch.tensor(
        list(json.dumps(existing_conf).encode("utf-8")), dtype=torch.uint8,
    )
    updated = _update_comfy_quant(blob, act_unsigned=True)
    conf = json.loads(bytes(updated.tolist()).decode("utf-8"))
    assert conf["format"] == "svdquant_w4a4"
    assert conf["full_precision_matrix_mult"] is True
    assert conf["act_unsigned"] is True


def test_drops_stale_act_unsigned_on_signed_layer():
    """If a signed layer's ckpt carries a stale act_unsigned=True, the converter
    should drop it rather than leave a lie in the metadata."""
    import torch
    stale_conf = {"format": "svdquant_w4a4", "act_unsigned": True}
    blob = torch.tensor(list(json.dumps(stale_conf).encode("utf-8")), dtype=torch.uint8)
    updated = _update_comfy_quant(blob, act_unsigned=False)
    conf = json.loads(bytes(updated.tolist()).decode("utf-8"))
    assert "act_unsigned" not in conf


if __name__ == "__main__":
    # Runnable standalone without pytest (tools dir has existing test_interop.py
    # following the same plain-function pattern).
    test_layer_name_predicate()
    test_json_blob_round_trip()
    test_preserves_existing_blob_fields()
    test_drops_stale_act_unsigned_on_signed_layer()
    print(f"converter metadata tests PASS")
