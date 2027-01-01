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

The build also calls one SGLang method and relies on what it leaves: the rows a
rotary embedding adds to its RoPE table, which ``weights.settle_rope`` has made
before the launches' copy of the table is taken. It is pinned the same way
(``CALLED``).

Check mode relies on one more thing, of an SGLang that has
``moe.w4a16_experts_gfx942`` alone: that its scheme runs the routed experts in that
kernel only where it has prepared it (``forward.EXPERTS_KERNEL``). The name is newer
than the oldest SGLang this package serves, so no digest and no ``SGLANG_READS``
entry can hold it: the scheme's source is read for it instead.
"""

import ast
import hashlib
import inspect
from importlib.util import find_spec
from pathlib import Path

import pytest
from sglang.srt.layers import aux_hidden_states
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers import mm_utils
from sglang.srt.models import minimax_m3, minimax_m3_vl

from sgl_amd_mono.minimax_m31.gfx942 import forward as F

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

# (owner, function) -> sha256 prefix of inspect.getsource, and what in
# sgl_amd_mono/minimax_m31/gfx942/ calls it and relies on what it leaves. Taken at
# SGLang 341c186447.
CALLED = {
    # the rows a rotary embedding adds to its table: the build has them made before
    # it copies the table, with the argument SGLang's own
    # reserve_rope_cache_for_long_sequences gives (the last position to hold), so
    # that a row is the row SGLang's later call would have made
    (RotaryEmbedding, "_ensure_cos_sin_cache_length"): (
        "28da2c6d0249fdfe",
        "weights.settle_rope",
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


@pytest.mark.parametrize("key", list(CALLED), ids=_name)
def test_what_the_build_calls_has_not_drifted(key):
    owner, function = key
    want, caller = CALLED[key]
    src = inspect.getsource(getattr(owner, function))
    got = hashlib.sha256(src.encode()).hexdigest()[:16]
    assert got == want, (
        f"{_name(key)} changed ({want} -> {got}). "
        f"sgl_amd_mono/minimax_m31/gfx942/{caller} calls it and relies on what it "
        f"leaves: read the diff, update {caller} if its call or what it relies on is "
        f"affected, then put {got} here in the same commit."
    )


# SGLang's scheme of the routed experts, and the kernel a newer one runs a batch of
# up to 64 rows in on gfx942
SCHEME = "srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py"
EXPERTS_KERNEL_CALL = "w4a16_experts_gfx942"
# the kernel's own package: an SGLang that has it has a scheme that runs the kernel
EXPERTS_KERNEL_PACKAGE = "kernels/ops/moe/w4a16_experts_gfx942"


def _needs_the_kernel_prepared(test: ast.expr) -> bool:
    """Whether an ``if`` test holds only where ``<object>.<EXPERTS_KERNEL> is not
    None``: the comparison itself, or an ``and`` with it among its terms."""
    conjunction = isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
    return any(
        isinstance(term, ast.Compare)
        and isinstance(term.left, ast.Attribute)
        and term.left.attr == F.EXPERTS_KERNEL
        and len(term.ops) == 1
        and isinstance(term.ops[0], ast.IsNot)
        and isinstance(term.comparators[0], ast.Constant)
        and term.comparators[0].value is None
        for term in (test.values if conjunction else [test])
    )


def _kernel_calls(node: ast.AST, tests: tuple = ()) -> list:
    """Every call of ``EXPERTS_KERNEL_CALL`` under ``node``, as whether one of the
    ``if`` statements it is in the body of (``tests``: those around ``node``) needs
    the kernel prepared."""
    found = []
    if isinstance(node, ast.Call):
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        if name == EXPERTS_KERNEL_CALL:
            found.append(any(_needs_the_kernel_prepared(test) for test in tests))
    for child in ast.iter_child_nodes(node):
        inside = isinstance(node, ast.If) and any(child is s for s in node.body)
        found += _kernel_calls(child, tests + (node.test,) if inside else tests)
    return found


def test_the_experts_kernel_runs_only_where_the_scheme_prepared_it():
    """Check mode holds a step with SGLang's routed experts on triton_kernels, the
    path the launches reproduce, by leaving the scheme's kernel unprepared for the
    step (``forward._experts_on_triton_kernels``). That holds while the scheme calls
    the kernel under ``self._w4a16_experts is not None`` alone. An SGLang before the
    kernel calls it nowhere, and has nothing to hold. One that has the kernel's
    package and a scheme found calling it nowhere runs it under another name, which
    the name check mode leaves unprepared may not keep off."""
    root = Path(find_spec("sglang").origin).resolve().parent
    calls = _kernel_calls(ast.parse((root / SCHEME).read_text()))
    assert all(calls), (
        f"{SCHEME} calls {EXPERTS_KERNEL_CALL} where its scheme's "
        f"{F.EXPERTS_KERNEL} may be None ({calls.count(False)} of {len(calls)} "
        "calls): sgl_amd_mono/minimax_m31/gfx942/forward.py's "
        "_experts_on_triton_kernels no longer keeps SGLang's routed experts on "
        "triton_kernels in a step check mode holds. Read the scheme's dispatch and "
        "repair it."
    )
    assert calls or not (root / EXPERTS_KERNEL_PACKAGE).is_dir(), (
        f"this SGLang has {EXPERTS_KERNEL_PACKAGE}, and {SCHEME} calls "
        f"{EXPERTS_KERNEL_CALL} nowhere: it runs the kernel under another name, "
        f"which leaving {F.EXPERTS_KERNEL} unprepared may not keep off. Read the "
        "scheme's dispatch, then repair _experts_on_triton_kernels and this test."
    )
