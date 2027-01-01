# SPDX-License-Identifier: Apache-2.0
"""The SGLang forward GLM-5.3's forward on gfx942 reproduces (``gfx942/forward.py``),
pinned by normalized AST digest.

``spec._Built.forward`` is ``DeepseekV2ForCausalLM.forward`` for a routed step, and
``forward.Built._backbone`` is ``DeepseekV2Model.forward`` with every layer a
launch: where layer 0 is a dense launch it opens as that forward does, with SGLang's
embedding and the residual stream's start, and settles the embedding's rows as
``DeepseekV2DecoderLayer.forward`` takes them at its opening. Check mode's
reference calls SGLang's layer as that forward's loop calls it. ``SGLANG_READS``
catches a rename; it cannot catch a new argument of the layer call, another order of
the forward's opening, or a layer that takes its input another way.

Digests hash the parsed AST with comments, docstrings, and formatting stripped
(no SGLang runtime module is imported). When a digest fails: read the SGLang change
next to ``gfx942/forward.py`` and ``check.py``'s ``reference`` (which calls the layer
the same way), update them if a routed decode or verify step is affected, then put
the new digest here in the same commit. Never update a digest without reading the
diff.
"""

import ast_drift
import pytest

MODEL_FILE = "srt/models/deepseek_v2.py"

# (class, method) -> normalized AST sha256 prefix, and what in sgl_amd_mono/glm53
# reproduces it
PINNED = {
    ("DeepseekV2ForCausalLM", "forward"): (
        "2872686b579afe8f",
        "spec._Built.forward (gfx942/forward.Built.forward: without gradients)",
    ),
    ("DeepseekV2Model", "forward"): (
        "32c0c7b5eb927691",
        "gfx942/forward.Built._backbone (where layer 0 is a dense launch: the "
        "embedding and the residual stream's start) and check.reference (each "
        "layer's call)",
    ),
    ("DeepseekV2DecoderLayer", "forward"): (
        "463bcde0586c3e78",
        "gfx942/forward.Built._backbone's fold of the embedding's rows before layer "
        "0's dense launch, and check.reference's call of the layer",
    ),
}


@pytest.mark.parametrize(
    ("cls", "method"), sorted(PINNED), ids=lambda p: p if isinstance(p, str) else str(p)
)
def test_the_reproduced_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = ast_drift.ast_digest(MODEL_FILE, f"{cls}.{method}")
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). sgl_amd_mono/glm53: {mirror} "
        "reproduces it: read the diff, update the plugin if a routed decode or verify "
        f"step is affected, then put {got} here in the same commit."
    )
