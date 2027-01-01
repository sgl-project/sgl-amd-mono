# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx950: the checkpoints the launches run
(``gfx950/admission.quant_reason``), item by item. The FP8 checkpoint is block-128. The
MXFP4 one has FP4 weights and FP4 inputs, per group of 32 with an E8M0 scale, the
weights static and the inputs dynamic. A config that differs from them in one item is
refused, with the reason that shows it. The check reads the config's dictionary alone:
this file runs on every ISA."""

import pytest

from sgl_amd_mono.glm53.gfx950.admission import quant_reason

FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
# amd/GLM-5.2-MXFP4's global_quant_config (the fields the check reads)
WEIGHT = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "group_size": 32,
    "scale_format": "e8m0",
    "is_dynamic": False,
}
INPUTS = {**WEIGHT, "is_dynamic": True}


def _quark(weight=WEIGHT, inputs=INPUTS):
    return {
        "quant_method": "quark",
        "global_quant_config": {"weight": weight, "input_tensors": inputs},
    }


def _refused(quant, changed):
    why = quant_reason(quant)
    assert why is not None, "a checkpoint the launches do not run was taken"
    assert why.startswith("needs the MXFP4 checkpoint") and repr(changed) in why


def test_the_fp8_and_the_mxfp4_checkpoint_are_taken():
    assert quant_reason(FP8) is None
    assert quant_reason(_quark()) is None
    # Quark's default scale format is E8M0: a config need not name it
    plain = {k: v for k, v in WEIGHT.items() if k != "scale_format"}
    assert quant_reason(_quark(plain, {**plain, "is_dynamic": True})) is None


@pytest.mark.parametrize("block", [[64, 64], [128, 64], None])
def test_an_fp8_checkpoint_is_block_128(block):
    why = quant_reason({**FP8, "weight_block_size": block})
    assert why == (
        f"needs the FP8 block-128 or the MXFP4 checkpoint, got 'fp8' {block!r}"
    )


@pytest.mark.parametrize(
    "item, value",
    [
        ("dtype", "fp8_e4m3"),
        ("qscheme", "per_channel"),
        ("group_size", 16),
        ("scale_format", "float32"),
    ],
)
@pytest.mark.parametrize("side", ["weight", "input_tensors"])
def test_an_mxfp4_checkpoint_is_fp4_per_group_of_32_with_an_e8m0(side, item, value):
    if side == "weight":
        changed = {**WEIGHT, item: value}
        _refused(_quark(weight=changed), changed)
    else:
        changed = {**INPUTS, item: value}
        _refused(_quark(inputs=changed), changed)


def test_mxfp4_weights_are_static_and_its_inputs_dynamic():
    dynamic_weight = {**WEIGHT, "is_dynamic": True}
    _refused(_quark(weight=dynamic_weight), dynamic_weight)
    static_inputs = {**INPUTS, "is_dynamic": False}
    _refused(_quark(inputs=static_inputs), static_inputs)
