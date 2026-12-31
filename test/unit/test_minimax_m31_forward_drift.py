# SPDX-License-Identifier: Apache-2.0
"""Pin the target and draft entry points replaced by the MiniMax M3.1 text forward."""

import ast
import hashlib
from importlib.util import find_spec
from pathlib import Path

import pytest

MODELS = Path(find_spec("sglang").origin).parent / "srt/models"


@pytest.mark.parametrize(
    "module, cls, digest",
    [
        ("dspark_minimax", "MiniMaxDraftBackbone", "b3de6bd10b3c8a18"),
        ("minimax_m3", "MiniMaxM3DecoderLayer", "b46633ee614908ac"),
        ("minimax_m3", "MiniMaxM3Model", "2b4a6ae302e048ec"),
        ("minimax_m3", "MiniMaxM3SparseForCausalLM", "6c9ed95ef7b31c12"),
        (
            "minimax_m3_vl",
            "MiniMaxM3SparseForConditionalGeneration",
            "f59fb5a6d1031edd",
        ),
    ],
)
def test_text_forward_has_not_drifted(module, cls, digest):
    # Importing the model would also load optional accelerator packages.
    source = (MODELS / f"{module}.py").read_text()
    owner = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == cls
    )
    method = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    code = ast.get_source_segment(source, method)
    actual = hashlib.sha256(code.encode()).hexdigest()[:16]
    assert actual == digest, (
        f"{cls}.forward changed to {actual}. Review the text path, residual "
        "boundaries and DSpark taps in minimax_m31/serving/forward.py before repinning."
    )
