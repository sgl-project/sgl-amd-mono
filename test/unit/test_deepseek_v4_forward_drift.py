"""The SGLang methods DeepSeek-V4-Pro's span launches stand in for, pinned by
source digest on SGLang f2b45e51cf.

``layer_launch.py`` switches each served layer's ``forward`` to two launches for the
length of a routed DSpark verify step, with SGLang's indexer scoring and sparse
attention between them. The launches compute what these methods compute, and the
glue keeps the calls around them as SGLang makes them. ``SGLANG_READS`` catches a
rename. It cannot catch a changed branch, and a changed branch here gives wrong
tokens on routed steps and right tokens everywhere else.

The digests are of the source text (no SGLang module is imported), so the test
fails on any change of one of these methods, a comment included. When it does:
read the SGLang change next to what is named below, update the launch or the glue
if a routed verify step is affected, then put the new digest here in the same
commit.
"""

import ast
import hashlib
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import pytest

ROOT = Path(find_spec("sglang").origin).resolve().parent

# (file under the sglang package, definition) -> (sha256 prefix of its source,
# what in sgl_amd_mono/deepseek_v4 stands in for it or follows it)
PINNED = {
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDecoderMixin.forward"): (
        "41cbbdddd8cb7288",
        "layer_launch.LayerForward (the whole layer at a routed step: the opening "
        "boundary and the attention's front in the pre launch, SGLang's sparse "
        "attention, the rest of the layer in the post launch)",
    ),
    ("srt/models/deepseek_v4.py", "MQALayer._forward_prepare"): (
        "241684749d7c188c",
        "the pre launch (the front and the compressors) and "
        "layer_launch.LayerForward._attention_after_pre, which runs the indexer's "
        "scoring as this method calls it",
    ),
    ("srt/models/deepseek_v4.py", "MQALayer.forward"): (
        "2eec9b374a01f0dd",
        "layer_launch.LayerForward._attention and _arm (the order: the prepare, the "
        "sparse attention on the pre launch's packed Q, wo_a, wo_b)",
    ),
    ("srt/models/deepseek_v4.py", "MQALayer._project_wo_a"): (
        "8474c5e6c46b8d4d",
        "the post launch's wo_a (on the decode's MXFP8 output, which "
        "layer_launch.LayerForward._attention hands on)",
    ),
    ("srt/models/deepseek_v4.py", "MQALayer._project_wo_b"): (
        "be7f75805d301bce",
        "the post launch's wo_b and the all-reduce after it",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "_prepare_ffn_input"): (
        "fc05009bb3b766ec",
        "the post launch's closing boundary of the attention half; "
        "layer_launch.LayerForward._run calls it where the attention gave no fused "
        "decode output",
    ),
    (
        "srt/models/deepseek_v4_platform_stage.py",
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync",
    ): (
        "94eb58d81bb97d2e",
        "the post launch's FFN half, which moves no rows as MoeRowTransport does "
        "(layer_launch.server_blockers: no attention DP, no MoE all-to-all)",
    ),
    ("srt/layers/attention/dsv4/compressor.py", "Compressor._compute_wkv_gate"): (
        "35bb85329b0f2434",
        "the pre launch's compressor projections (the attention's and the indexer's)",
    ),
    (
        "srt/layers/attention/dsv4/compressor_v2.py",
        "CompressorBackendMixin._forward_compress_all_in_one",
    ): (
        "328d87636d54d89a",
        "the pre launch's state rows and block tails (the compress this method runs "
        "on a step's rows)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.forward"): (
        "4d66b216c41ea596",
        "layer_launch.LayerForward._attention_after_pre's call of the indexer",
    ),
    (
        "srt/layers/attention/dsv4/indexer.py",
        "C4IndexerBackendMixin._forward_prepare_normal",
    ): (
        "7e724861944d1fac",
        "layer_launch.LayerForward._attention_after_pre (the indexer scores a pre "
        "launch's q and weights with skip_compressor: no compressor call)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.compute_weights"): (
        "b76a36c4efb23ee1",
        "the pre launch's idx.weights, given to the indexer "
        "(layer_launch.LayerForward._attention_after_pre)",
    ),
    ("srt/layers/attention/dsv4/indexer.py", "C4Indexer.compute_q"): (
        "ca623ae3696705b9",
        "the pre launch's idx.q_fp4 and idx.q_scale, given to the indexer "
        "(layer_launch.LayerForward._attention_after_pre)",
    ),
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.forward"): (
        "45f9295494df775d",
        "the post launch's FFN half (the router, the experts, the ranks' sum)",
    ),
    # SGLang #56874: the shared experts on a second stream next to the routed ones,
    # for Mistral Large 4 on SM100 with the shared experts not fused; a served layer
    # has them fused (layer_state.moe_blockers) and never takes that branch
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.forward_normal"): (
        "8b0229e30fda227f",
        "the post launch's FFN half (the router, the experts, a hash-routed layer's "
        "scale, then the ranks' sum)",
    ),
    ("srt/models/deepseek_v2.py", "DeepseekV2MoE.gate_and_topk"): (
        "b55e30234e41f588",
        "the post launch's router",
    ),
    ("srt/layers/moe/fused_moe_triton/layer.py", "FusedMoE.forward"): (
        "269cd7d728aac744",
        "the post launch's experts",
    ),
}


@lru_cache(maxsize=None)
def _definitions(file: str) -> dict:
    """The source of every function of ``file``, by its name (``Class.method``)."""
    text = (ROOT / file).read_text()
    found = {}
    for node in ast.parse(text).body:
        owned = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for f in owned:
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[prefix + f.name] = ast.get_source_segment(text, f)
    return found


def _digest(file: str, name: str) -> str:
    return hashlib.sha256(_definitions(file)[name].encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("file", "name"), sorted(PINNED), ids=lambda p: p.rsplit("/", 1)[-1]
)
def test_what_a_launch_stands_in_for_has_not_drifted(file, name):
    assert name in _definitions(file), f"{file} has no {name} any more"
    want, mirror = PINNED[file, name]
    got = _digest(file, name)
    assert got == want, (
        f"{name} ({file}) changed ({want} -> {got}). In sgl_amd_mono/deepseek_v4, "
        f"{mirror} stands in for it: read the diff, update the launch or the glue if "
        f"a routed verify step is affected, then put {got} here."
    )
