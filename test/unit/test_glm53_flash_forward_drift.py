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
parameters are pinned by name and place, and the functions by source digest. A
digest fails on any change, including a comment.

This file runs in every process, whatever ISA it builds for: it reads SGLang only,
and the CPU run is what guards these functions for MI300X.

When one fails: read the SGLang change next to ``Built._own_layer`` (the message
names what of the function it depends on), decide whether a routed verify step is
affected, update ``_own_layer`` if it is, then put the new digest here, in the same
commit. Never put a digest here without that reading.
"""

import hashlib
import inspect

import pytest
from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.models import glm5_next

FILE = "sgl_amd_mono/glm53_flash/gfx942/forward.py"
MIRROR = f"{FILE}'s Built._own_layer"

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

# function -> sha256 prefix of inspect.getsource, and what of it ``_own_layer``
# depends on (the failure names it)
PINNED = {
    (glm5_next.Glm5NextModel, "forward"): (
        "a466b2ff24b83e45",
        "the loop over the layers: the two allocators it makes and their sizes, the "
        "arguments it calls a layer with and their order, the top-k it passes from "
        "one layer to the next",
    ),
    (glm5_next.Glm5NextDecoderLayer, "forward"): (
        "a2b273d80f7537d8",
        "the layer: it takes the batch's written streams and returns (its own four "
        "streams with its residual update written, its top-k)",
    ),
    (glm5_next.Glm5NextDecoderLayer, "_run_attn"): (
        "87f3ae8ea9f69637",
        "a KDA or dense layer returns no top-k, so the layer after a launch is "
        "passed none",
    ),
    (batch, "set_written"): (
        "f2415c6cc7ea96be",
        "how a launch's output becomes the batch's written residual stream before "
        "the layer",
    ),
    (batch, "take_output"): (
        "33e9b02cedc6f0f0",
        "how the layer's streams are taken back once its residual update is "
        "written (it raises on a pending one)",
    ),
}


def _name(owner, function: str) -> str:
    return f"{getattr(owner, '__qualname__', owner.__name__)}.{function}"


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


@pytest.mark.parametrize(
    ("owner", "function"),
    sorted(PINNED, key=lambda k: _name(*k)),
    ids=lambda p: p if isinstance(p, str) else getattr(p, "__name__", str(p)),
)
def test_what_the_mixed_step_takes_from_sglang_has_not_drifted(owner, function):
    want, depends = PINNED[owner, function]
    src = inspect.getsource(getattr(owner, function))
    got = hashlib.sha256(src.encode()).hexdigest()[:16]
    assert got == want, (
        f"SGLang's {_name(owner, function)} changed ({want} -> {got}). "
        f"GLM-5.3-Flash's mixed step on gfx942 (MI300X) depends on it: {MIRROR} "
        f"takes from it {depends}. Read the SGLang diff next to _own_layer (and "
        f"_leave / _enter in {FILE}), update them if a routed verify step is "
        f"affected, then put {got} here in the same commit. Do not repin without "
        f"re-reading that forward: a wrong call gives wrong tokens on routed steps "
        f"only."
    )
