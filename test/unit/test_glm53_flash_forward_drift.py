# SPDX-License-Identifier: Apache-2.0
"""What GLM-5.3-Flash's mixed step on gfx942 takes from SGLang's own forward, pinned.

On gfx942 a routed verify step runs SGLang's own decoder layer for the layers that
have no launch, between the launches of the others
(``sgl_amd_mono/glm53_flash/gfx942/forward.py``, ``Built._own_layer``). It calls the
layer as ``Glm5NextModel.forward``'s loop calls it: the same arguments in the same
places, the model's two allocators, the top-k the previous layer returned. And it
moves the four streams in and out through the batch's residual stream.

``SGLANG_READS`` catches a rename. It cannot catch a parameter that moved, a loop
that hands its layers something else, or a layer that returns something else: those
give wrong tokens on routed steps and right tokens everywhere else. So the layer's
parameters are pinned by name and place, and the functions by a digest of their
parsed source (``ast_drift.ast_digest``): comments, docstrings and formatting are
stripped first, so a digest fails on any change of a function's code and on no
change of those alone.

Around the layers a routed step stands in for SGLang's own forward on both ISAs
(``sgl_amd_mono/glm53_flash/spec.py``): ``_Built.forward`` for the model's outer
forward, and the tail launch with ``normed_rows`` for the two calls the model's
forward ends with (``complete_output``, ``final_norm``). Those three are pinned too.

This file runs in every process, whatever ISA it builds for: it reads SGLang only.
The CI's nodes cannot run MI300X's serving tests, so for MI300X the CPU run is the
one guard of what is pinned here, and of nothing else. What SGLang computes inside
the layers the launches replace is not pinned: a change of it is seen by the
serving test's check class, run by hand on MI300X. Nor is
``general_mm_embed_routine`` (``sglang.srt.managers.mm_utils``), which the outer
forward calls on a step without input embeds to look the tokens' embeddings up and
call the model with them: a routed step reads the embedding's rows itself and the
check's reference for layer 0 calls ``embed_tokens``, so a change of that routine
is left to the serving test's classes against stock.

When one fails: read the SGLang change next to the code the message names (it says
what of the function that code depends on), decide whether a routed verify step is
affected, update that code if it is, then put the new digest here, in the same
commit. Never put a digest here without that reading.
"""

import inspect

import ast_drift
import pytest
from sglang.srt.models import glm5_next

FILE = "sgl_amd_mono/glm53_flash/gfx942/forward.py"
MIRROR = f"{FILE}'s Built._own_layer"
SPEC = "sgl_amd_mono/glm53_flash/spec.py"

# where the pinned functions are defined, under ``sglang/``: the model's classes,
# and the functions of the residual batch module
MODEL_FILE = "srt/models/glm5_next.py"
BATCH_FILE = "srt/layers/layer_boundary/residual/batch.py"
BATCH = "sglang.srt.layers.layer_boundary.residual.batch"

# what ``_own_layer`` passes the layer, in the model's loop's order: these by place
POSITIONAL = (
    "positions",
    "hidden_states",
    "forward_batch",
    "zero_allocator",
    "gemm_output_zero_allocator",
)
# and this by name
KEYWORD = "prev_topk_indices"

# (a class of the model's file or the residual batch module, a method that class
# defines itself or a function of that module) -> the sha256 prefix of its
# normalized AST, the code that stands in for it or calls it, and what of the
# function that code depends on (the failure names both)
PINNED = {
    ("Glm5NextModel", "forward"): (
        "703f2204932ac758",
        MIRROR,
        "the loop over the layers: the two allocators it makes and their sizes, the "
        "arguments it calls a layer with and their order, the top-k it passes from "
        "one layer to the next",
    ),
    ("Glm5NextDecoderLayer", "forward"): (
        "6f14264502c7ec68",
        MIRROR,
        "the layer: it takes the batch's written streams and returns (its own four "
        "streams with its residual update written, its top-k)",
    ),
    ("Glm5NextDecoderLayer", "_run_attn"): (
        "91db8c75271178fb",
        MIRROR,
        "a KDA or dense layer returns no top-k, so the layer after a launch is "
        "passed none; its layer-split KV prefetch acts only on context-parallel "
        "extend batches, never on a verify step, so a launch may skip it",
    ),
    (BATCH, "set_written"): (
        "61bd8ac4a14b9ab7",
        MIRROR,
        "how a launch's output becomes the batch's written residual stream before "
        "the layer",
    ),
    (BATCH, "take_output"): (
        "af9b856199a3fe3f",
        MIRROR,
        "how the layer's streams are taken back once its residual update is "
        "written (it raises on a pending one)",
    ),
    ("Glm5NextForConditionalGeneration", "forward"): (
        "3d512418e2b726eb",
        f"{SPEC}'s _Built.forward",
        "the model's outer forward: the input-scattered context it calls the model "
        "in, and what it hands the logits processor (the tokens, the model's hidden "
        "states, the LM head, the batch, the aux hidden states). Its branch for "
        "input embeds a routed step leaves to SGLang; the spec refuses a model with "
        "mrope positions at startup",
    ),
    (BATCH, "complete_output"): (
        "917d4c07cdedc9e3",
        f"{SPEC}'s normed_rows and the tail launch (_Built._backbone)",
        "the model's forward completes the last layer's output and keeps its "
        "residual update pending for the final norm: both build that pair "
        "themselves from the last layer's owed output (the owed post applied, the "
        "four streams contracted)",
    ),
    (BATCH, "final_norm"): (
        "f914d8c9d47b15b7",
        f"{SPEC}'s normed_rows and the tail launch (_Built._backbone)",
        "the model's last call: it clears the batch's residual stream, which "
        "_backbone does itself, then adds the pending update and applies the "
        "model's final norm, which the tail launch computes and normed_rows applies "
        "for the hidden states a step returns",
    ),
}


def _where(owner: str, function: str) -> tuple:
    """(the file under ``sglang/``, the name ``ast_drift`` knows the function by)."""
    if owner == BATCH:
        return BATCH_FILE, function
    return MODEL_FILE, f"{owner}.{function}"


def test_the_layer_takes_the_mixed_step_s_arguments_where_it_passes_them():
    params = inspect.signature(glm5_next.Glm5NextDecoderLayer.forward).parameters
    names = list(params)
    fix = (
        f"{MIRROR} (GLM-5.3-Flash's mixed step on gfx942 / MI300X) calls the "
        f"layer with {POSITIONAL} by place and {KEYWORD} by name: change that call "
        f"to the new parameters, and POSITIONAL / KEYWORD here, in the same commit."
    )
    assert tuple(names[1 : 1 + len(POSITIONAL)]) == POSITIONAL, (
        f"Glm5NextDecoderLayer.forward takes {names[1:]}. {fix}"
    )
    assert KEYWORD in params, f"Glm5NextDecoderLayer.forward takes {names[1:]}. {fix}"
    # what it does not pass has a default
    rest = [n for n in names[1 + len(POSITIONAL) :] if n != KEYWORD]
    required = [n for n in rest if params[n].default is inspect.Parameter.empty]
    assert not required, (
        f"Glm5NextDecoderLayer.forward needs {required}, which the call does not "
        f"pass. {fix}"
    )


@pytest.mark.parametrize(("owner", "function"), sorted(PINNED))
def test_what_the_mixed_step_takes_from_sglang_has_not_drifted(owner, function):
    want, mirror, depends = PINNED[owner, function]
    got = ast_drift.ast_digest(*_where(owner, function))
    assert got == want, (
        f"SGLang's {owner}.{function} changed ({want} -> {got}). "
        f"GLM-5.3-Flash's routed step (the mixed step on gfx942 / MI300X) depends "
        f"on it: {mirror} takes from it {depends}. Read the SGLang diff next to "
        f"that code (for _own_layer, _leave and _enter in {FILE} as well), update "
        f"it if a routed verify step is affected, then put {got} here in the same "
        f"commit. Do not repin without that reading: a wrong copy gives wrong "
        f"tokens on routed steps only."
    )
