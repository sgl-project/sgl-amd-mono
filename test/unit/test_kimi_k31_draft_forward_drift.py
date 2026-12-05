# SPDX-License-Identifier: Apache-2.0
"""The DSpark/DFlash draft forwards that ``kimi_k31/draft.py`` reproduces for a
routed step, pinned by source digest on SGLang main.

``draft._attn_pre_o_proj`` reproduces ``DFlashAttention.forward`` up to
``o_proj``, and ``draft._Draft.forward`` reproduces ``DFlashDraftModel.forward``
and ``DFlashDecoderLayer.forward`` around ``draft_post_mlp``.
"""

import hashlib
import inspect

import pytest
from sglang.srt.models import dflash, dspark

PINNED = {
    (dflash, "DFlashAttention", "forward"): (
        "694bc1960ac0c40f",
        "draft._attn_pre_o_proj",
    ),
    (dflash, "DFlashDecoderLayer", "forward"): (
        "4a88c89a4f06e579",
        "draft._Draft.forward",
    ),
    (dflash, "DFlashDraftModel", "forward"): (
        "fa08862b460a7177",
        "draft._Draft.forward",
    ),
    (dspark, "DSparkDraftModel", "forward"): (
        "fa08862b460a7177",
        "draft._Draft.forward",
    ),
}


def _digest(mod, cls: str, method: str) -> str:
    src = inspect.getsource(getattr(getattr(mod, cls), method))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("mod", "cls", "method"),
    sorted(PINNED, key=lambda k: (k[1], k[2])),
    ids=lambda p: p if isinstance(p, str) else getattr(p, "__name__", str(p)),
)
def test_the_served_draft_forward_has_not_drifted(mod, cls, method):
    want, mirror = PINNED[mod, cls, method]
    got = _digest(mod, cls, method)
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). sgl_amd_mono/kimi_k31's "
        f"{mirror} reproduces it: read the diff, update {mirror} if a routed "
        f"draft step is affected, then put {got} here."
    )
