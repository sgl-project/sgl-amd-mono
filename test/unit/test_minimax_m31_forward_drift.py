# SPDX-License-Identifier: Apache-2.0
"""The SGLang forward MiniMax-M3.1-Flash's gfx942 forward reproduces, pinned by
source digest.

``sgl_amd_mono/minimax_m31/gfx942/forward.py`` replaces the whole model forward for a
routed DSpark verify step, a segment at a time: ``Built`` is a copy of what SGLang's
own forward does, from the vision-language wrapper down to the attention's
``forward``. ``SGLANG_READS`` catches a rename, and
``test_minimax_m31_gfx942_forward.py`` runs both over stand-ins and catches a call
that moved. Neither catches a line SGLang adds between those calls, which gives wrong
tokens on routed steps and right tokens everywhere else.

This test fails whenever one of those functions changes at all, including on a
comment. When it fails, read the SGLang function next to the plugin function named
below, decide whether the change affects a routed verify step, update ``Built`` if it
does, then put the new digest here, in the same commit. Never update a digest
without reading the diff.
"""

import hashlib
import inspect

import pytest
from sglang.srt.layers import aux_hidden_states
from sglang.srt.managers import mm_utils
from sglang.srt.models import minimax_m3, minimax_m3_vl

# (owner, function) -> sha256 prefix of inspect.getsource, and what in
# sgl_amd_mono/minimax_m31/gfx942/forward.py reproduces it. Taken at SGLang
# 7ee124b527.
PINNED = {
    (minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration, "forward"): (
        "fb516356fa89f9a4",
        "Built.forward",
    ),
    # the embedding routine the wrapper enters the model through
    (mm_utils, "general_mm_embed_routine"): (
        "e26a6da8d463aafb",
        "Built._backbone",
    ),
    # only its branch for a step without multimodal inputs (decode, verify)
    (mm_utils, "prepare_mm_inputs"): (
        "fbaae30d48b9fe96",
        "Built._entry",
    ),
    # without two-batch overlap, pipeline ranks and the MegaMoE epilogue fusion,
    # which the spec refuses or gfx942 never takes
    (minimax_m3.MiniMaxM3Model, "forward"): (
        "063a0e9f884efbd2",
        "Built._backbone",
    ),
    # without the gfx950 norm quant and the MegaMoE epilogue fusion
    # (forward.walk_reasons refuses a model that has either)
    (minimax_m3.MiniMaxM3DecoderLayer, "forward"): (
        "0ed037c596a2bc88",
        "Built._layer, _front, _attn and _ffn",
    ),
    (minimax_m3.MiniMaxM3Attention, "forward"): (
        "9e3d5b85f208212e",
        "Built._front and _attn",
    ),
    # its sparse branch without an index value: the attention, then o_proj
    (minimax_m3.MiniMaxM3Attention, "forward_core"): (
        "0db6f62366fc71a3",
        "Built._core_handoff",
    ),
    # how SGLang takes and packs the hidden states a step captures: a launch's
    # buffer is lent to the capture, not copied into it, because the packing copies
    # two or more (it concatenates them); a lone one, which it hands on as it is,
    # the forward copies itself
    (aux_hidden_states.AuxHiddenStateList, "capture"): (
        "ad4641bc7d727ad2",
        "Built._whole_handoff's capture",
    ),
    (aux_hidden_states, "pack_aux_hidden_states"): (
        "361c2dbc042ef754",
        "Built._captured",
    ),
}


def _name(key) -> str:
    owner, function = key
    return f"{getattr(owner, '__name__', owner).rsplit('.', 1)[-1]}.{function}"


@pytest.mark.parametrize("key", list(PINNED), ids=_name)
def test_the_reproduced_forward_has_not_drifted(key):
    owner, function = key
    want, mirror = PINNED[key]
    src = inspect.getsource(getattr(owner, function))
    got = hashlib.sha256(src.encode()).hexdigest()[:16]
    assert got == want, (
        f"{_name(key)} changed ({want} -> {got}). "
        f"sgl_amd_mono/minimax_m31/gfx942/forward.py's {mirror} reproduces it: read "
        f"the diff, update {mirror} if a routed verify step is affected, then put "
        f"{got} here in the same commit."
    )
