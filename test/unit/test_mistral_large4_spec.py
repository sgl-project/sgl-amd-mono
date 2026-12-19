"""The Mistral Large 4 decode monokernel spec on CPU: its registry entry, the config
and context refusals, the layer kinds the kernels serve, the FP8 unshuffle of the
weights SGLang preshuffled, and the build key of each layer kind's kernel copy."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.common import plan
from sgl_amd_mono.mistral_large4 import spec, weights
from sgl_amd_mono.mistral_large4.gfx950 import sources
from sgl_amd_mono.mistral_large4.gfx950.runtime import variants

# Mistral Large 4's text config (the Pixtral wrapper's text_config), with the index
# keys unrotated as the kernels need
TEXT = dict(spec.TEXT_CONFIG, index_apply_hadamard=False)


def _hf(**text):
    return SimpleNamespace(
        model_type="pixtral", text_config=SimpleNamespace(**dict(TEXT, **text))
    )


def _config_reasons(hf, page_size=64):
    with mock.patch.object(spec.importlib.util, "find_spec", return_value=object()):
        return spec._config_disable_reasons(SimpleNamespace(page_size=page_size), hf)


def test_the_pixtral_wrapper_selects_the_spec():
    key = ("PixtralForConditionalGeneration", "pixtral")
    assert sgl_amd_mono.SPECS[key] == "sgl_amd_mono.mistral_large4.spec:SPEC"
    assert spec.SPEC.requires.hf_config == {"model_type": "pixtral"}


def test_the_checkpoint_config_is_accepted():
    assert _config_reasons(_hf()) == []


def test_rotated_index_keys_are_refused_with_the_override_to_pass():
    # SGLang's indexer rotates by default (no index_apply_hadamard in the config)
    hf = _hf()
    del hf.text_config.index_apply_hadamard
    (reason,) = _config_reasons(hf)
    assert "index_apply_hadamard" in reason and "--json-model-override-args" in reason


def test_another_geometry_or_page_size_is_refused():
    assert any("hidden_size" in r for r in _config_reasons(_hf(hidden_size=7168)))
    assert any("page size 128" in r for r in _config_reasons(_hf(), page_size=128))
    no_text = SimpleNamespace(model_type="pixtral")
    assert _config_reasons(no_text) == [
        "no text_config (expected Mistral Large 4's Pixtral wrapper)"
    ]


@pytest.mark.parametrize(
    "context, tp, refused",
    [
        (1 << 20, 4, False),  # TP4 runs the indexer with context parallelism
        (spec.MAX_CONTEXT, 8, False),
        (1 << 20, 8, True),  # SGLang's default context at TP8
    ],
)
def test_the_context_is_capped_without_the_indexers_context_parallelism(
    context, tp, refused
):
    reasons = spec._context_reasons(context, tp)
    assert bool(reasons) == refused
    if refused:
        assert f"--context-length {spec.MAX_CONTEXT}" in reasons[0]


class IdentityRotaryEmbedding:
    """Named as SGLang's: the NoPE indexers' rotary embedding."""


def _layer(layer_id, rope, indexer=True, kv_source=None):
    ix = None
    if indexer:
        rotary = torch.nn.Identity() if rope else IdentityRotaryEmbedding()
        ix = SimpleNamespace(rotary_emb=rotary)
    attn = SimpleNamespace(
        layer_id=layer_id,
        has_rope=rope,
        indexer=ix,
        kv_source_layer_id=layer_id if kv_source is None else kv_source,
    )
    return SimpleNamespace(self_attn=attn)


def test_the_layer_kinds_follow_each_layer():
    layers = [
        _layer(0, rope=True),  # the dense layer 0: not a launch
        _layer(1, rope=True),
        _layer(2, rope=True, indexer=False),  # reads layer 1's top-k
        _layer(3, rope=False),
        _layer(4, rope=False, kv_source=3),
    ]
    K = weights.LayerKind
    assert weights.moe_kinds(layers) == [K.ROPE, K.ROPE_SHARED, K.NOPE, K.NOPE_KVS]


def test_a_shared_top_k_after_a_nope_indexer_is_refused():
    # the RoPE kernel's scratch holds the top-k a shared layer reads: a NoPE indexer
    # writes its own kind's scratch
    layers = [
        _layer(0, rope=True),
        _layer(1, rope=False),
        _layer(2, rope=True, indexer=False),
    ]
    with pytest.raises(weights.Ml4Unsupported, match="shared top-k"):
        weights.moe_kinds(layers)


def _aiter_shuffle(w):
    """AITER's shuffle_weight(layout=(16, 16)) for 1-byte elements."""
    *lead, n, k = w.shape
    b = w.reshape(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    return b.reshape(*lead, n, k).contiguous()


def test_the_fp8_unshuffle_inverts_aiters_shuffle():
    w = torch.randint(0, 256, (64, 256), dtype=torch.uint8)
    shuffled = _aiter_shuffle(w)
    assert not torch.equal(shuffled, w)
    assert torch.equal(weights.unshuffle_fp8(shuffled), w)


@pytest.mark.parametrize("kind", ["rope", "nope", "nope_kvs"])
def test_each_layer_kinds_copy_digests_as_the_kernel_module(kind):
    # runtime/variants.py loads the kernel package once per kind as
    # {its package}._kernels_<kind>; the copy's name gives no file, so it must map to
    # the module it was loaded from (an unmapped name raises FileNotFoundError)
    copy = f"{variants.__package__}._kernels_{kind}.kernel"
    canonical = "sgl_amd_mono.mistral_large4.gfx950.mono.kernel"
    assert sources.kernel_sources(copy) == plan.kernel_sources(canonical)


def test_the_build_key_carries_the_layer_kind():
    """The kinds' kernel copies differ only in module constants, which FlyDSL does not
    key: without them in the launcher's key, every kind would run one cached binary."""
    kernel = Path(sources.__file__).parent / "mono" / "kernel.py"
    tree = ast.parse(kernel.read_text())
    build = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_ml4_monokernel"
    )
    keyed = next(
        n
        for n in ast.walk(build)
        if isinstance(n, ast.Assign)
        and [getattr(t, "id", None) for t in n.targets] == ["keyed"]
    )
    reads = {n.id for n in ast.walk(keyed.value) if isinstance(n, ast.Name)}
    assert {"SOURCES", "locals", "NOPE_LAYER", "KV_SHARE"} <= reads
