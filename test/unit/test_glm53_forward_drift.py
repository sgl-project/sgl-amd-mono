# SPDX-License-Identifier: Apache-2.0
"""The SGLang forward GLM-5.3's mixed step reproduces (gfx942), pinned by source
digest.

``spec._Built.forward`` is ``DeepseekV2ForCausalLM.forward`` for a routed step, and
``mixed.MixedBuilt._backbone`` is ``DeepseekV2Model.forward``'s layer loop with some
layers replaced by launches: it calls SGLang's other layers as that loop calls them,
and hands the stream over at each change of side as ``DeepseekV2DecoderLayer.forward``
leaves and takes it (its MoE output owed at the end, completed by its next layer's
opening). ``SGLANG_READS`` catches a rename; it cannot catch a new argument of the
layer call, another order of the loop, or a layer that settles its output itself.

When a digest fails, read the SGLang change next to ``mixed.py`` and ``check.py``'s
``reference`` (which calls the layer the same way), update them if a routed decode or
verify step is affected, then put the new digest here, in the same commit.

The source is read without importing the model.
"""

import ast
import hashlib
from importlib.util import find_spec
from pathlib import Path

import pytest

SOURCE = Path(find_spec("sglang").origin).resolve().parent / "srt/models/deepseek_v2.py"
# (class, method) -> sha256 prefix of its source lines, and what reproduces it
PINNED = {
    ("DeepseekV2ForCausalLM", "forward"): (
        "16c0dd74510cb20d",
        "spec._Built.forward (mixed.MixedBuilt.forward: without gradients)",
    ),
    ("DeepseekV2Model", "forward"): (
        "173bdfada2f941f5",
        "mixed.MixedBuilt._backbone (the layer loop: the embedding, the residual "
        "stream's start, the top-k share, each layer's call)",
    ),
    ("DeepseekV2DecoderLayer", "forward"): (
        "0583e8c128b765af",
        "mixed.MixedBuilt._backbone's fold before a run of launches and set_written "
        "after it, and check.reference's call of the layer",
    ),
}


def _digest(cls: str, method: str) -> str:
    text = SOURCE.read_text()
    owner = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls
    )
    fn = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
    lines = text.splitlines(keepends=True)[first - 1 : fn.end_lineno]
    return hashlib.sha256("".join(lines).encode()).hexdigest()[:16]


@pytest.mark.parametrize(("cls", "method"), sorted(PINNED))
def test_the_reproduced_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = _digest(cls, method)
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). sgl_amd_mono/glm53: {mirror} "
        "reproduces it: read the diff, update the plugin if a routed decode or verify "
        f"step is affected, then put {got} here in the same commit."
    )
