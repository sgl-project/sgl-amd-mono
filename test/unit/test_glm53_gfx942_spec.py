# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942 (MI300X, MI325X) on CPU: the kinds of its layers' launches, the
widths and TP size it serves, each reason it refuses a setup with (a layer's tensors
a launch cannot read, an index key cache it cannot share with SGLang's indexer), and
each reason layer 0 is a dense launch on SGLang's embedding rows instead of a launch
from the step's tokens (``sgl_amd_mono/glm53/gfx942/admission.py``)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from test_glm53_spec import (
    CFG,
    GLM53,
    _dense_layer,
    _layer,
    _model,
    _mxfp4_moe,
    _vocab_module,
)

from sgl_amd_mono.glm53.gfx942 import admission as A

FNUZ = torch.float8_e4m3fnuz
OCP = torch.float8_e4m3fn
# the attention heads a rank holds at TP8
HEADS = 8


def _absorbed(layer, dtype=FNUZ, scale=None, heads=HEADS):
    """The layer with SGLang's absorbed W_UK / W_UV as it keeps them on gfx942: FNUZ
    with one scale a tensor."""
    attn = layer.self_attn
    attn.w_kc = torch.empty(heads, 192, 512, dtype=dtype)
    attn.w_vc = torch.empty(heads, 512, 256, dtype=dtype)
    attn.w_scale = torch.tensor(0.02) if scale is None else scale
    return layer


def _moe(**kw):
    """A MoE layer that reuses the previous top-k, as loaded on gfx942."""
    return _absorbed(_layer(**{"experts_dtype": FNUZ, "indexer": False, **kw}))


def test_what_gfx942_launches():
    assert A.WIDTHS == (2, 4, 8, 12, 16) and A.ROWS == tuple(range(1, 17))
    assert A.TP_SIZES == (8,)
    # every layer: the 57 MoE layers that reuse the previous layer's top-k, and the
    # layers that run their own indexer
    shared = A.launch_kinds(_launch_layers())["shared"]
    assert len(shared) == 57
    assert shared[:7] == [3, 4, 5, 7, 8, 9, 11] and shared[-3:] == [75, 76, 77]
    # the others: the dense layers, then every fourth
    assert sorted(set(range(78)) - set(shared)) == [0, 1, 2] + list(range(6, 78, 4))


def test_config_reasons():
    assert A.config_reasons(CFG, GLM53) == []
    cfg = SimpleNamespace(**{**vars(CFG), "dcp_size": 1})
    assert A.config_reasons(cfg, GLM53) == []
    cfg = SimpleNamespace(**{**vars(CFG), "dcp_size": 2})
    assert A.config_reasons(cfg, GLM53) == [
        "--dcp-size 2: the gfx942 launches are built without decode context parallelism"
    ]
    quark = SimpleNamespace(
        **{**vars(GLM53), "quantization_config": {"quant_method": "quark"}}
    )
    assert A.config_reasons(CFG, quark) == [
        "gfx942 runs the FP8 block-128 checkpoint only (it has no scaled FP4 MFMA for "
        "the MXFP4 one): got quant_method 'quark', weight_block_size None"
    ]
    bf16 = SimpleNamespace(**{**vars(GLM53), "quantization_config": None})
    assert "got quant_method None" in A.config_reasons(CFG, bf16)[0]
    # FP8, but not in the 128 x 128 blocks the launches read the scales of
    blocks = {"quant_method": "fp8", "weight_block_size": [64, 64]}
    other = SimpleNamespace(**{**vars(GLM53), "quantization_config": blocks})
    assert "weight_block_size [64, 64]" in A.config_reasons(CFG, other)[0]


def test_a_context_past_the_indexers_slices_is_refused():
    from sgl_amd_mono.glm53.gfx942 import layout as L

    assert L.INDEX_MAX_KEYS == L.INDEX_SEL_SLICES * L.INDEX_SLICE_KEYS == 1 << 20

    def served(context_len):
        # SGLang's ModelConfig sets its resolved context length on the HF config
        return SimpleNamespace(**{**vars(GLM53), "context_len": context_len})

    for fits in (None, 4096, 202752, 1 << 20):
        assert A.context_reason(fits) is None
        assert A.config_reasons(CFG, served(fits)) == []
    said = (
        "context length 1048577: a gfx942 launch that runs an indexer selects a "
        "row's top-k over at most 1048576 keys (128 slices of 8192, which its 64 KB "
        "of LDS holds)"
    )
    assert A.context_reason((1 << 20) + 1) == said
    assert A.config_reasons(CFG, served((1 << 20) + 1)) == [said]
    # beside the other reasons, not instead of them
    cfg = SimpleNamespace(**{**vars(CFG), "dcp_size": 2})
    reasons = A.config_reasons(cfg, served(2 << 20))
    assert len(reasons) == 2 and reasons[0].startswith("context length 2097152: ")
    assert reasons[1].startswith("--dcp-size 2: ")


def test_layer_reasons_name_what_a_launch_cannot_read():
    layers = _launch_layers()
    layers[3] = _moe(experts_dtype=OCP)  # not FNUZ: not what SGLang holds on gfx942
    layers[4] = _moe(shuffled=False)
    layers[5] = _absorbed(_layer(experts_dtype=FNUZ, indexer=False), dtype=OCP)
    layers[7] = _absorbed(
        _layer(experts_dtype=FNUZ, indexer=False), scale=torch.ones(2)
    )
    layers[8] = _moe(n_experts=256)
    layers[9] = _moe(runner=MoeRunnerBackend.TRITON)
    layers[11] = _absorbed(_layer(experts_dtype=FNUZ, indexer=False), heads=16)
    layers[12] = _absorbed(_layer(experts_dtype=FNUZ, indexer=False))
    layers[12].mlp = _mxfp4_moe()
    reasons = _model_reasons(layers)
    joined = " | ".join(reasons)
    for want in (
        "layer 3: needs block-FP8, MXFP4 or bf16 experts, got torch.float8_e4m3fn",
        "layer 5: needs w_kc / w_vc as bf16 or per-tensor FP8 E4M3 with a scalar "
        "w_scale, got torch.float8_e4m3fn",
        "layer 7: needs w_kc / w_vc as bf16 or per-tensor FP8 E4M3 with a scalar "
        "w_scale, got torch.float8_e4m3fnuz and w_scale tensor([1., 1.])",
        "layer 8: needs the shared expert fused as expert 256 (257 experts), got 256",
        "layer 9: needs the experts on SGLang's AITER MoE runner",
        "layer 11: needs w_kc [8, 192, 512] and w_vc [8, 512, 256], got (16, 192, 512)",
        "layer 12: MXFP4 experts: gfx942 has no scaled FP4 MFMA",
        "fused_qkv_a_proj_with_mqa of layer 4: needs AITER's (16, 16) FP8 layout",
    ):
        assert want in joined, joined
    assert len(reasons) == 8, reasons


def test_a_top_k_must_exist_before_the_first_launch():
    layers = [_moe() for _ in range(4)]
    assert _model_reasons(layers) == ["layer 0 reuses a top-k no layer computed"]


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_bf16_absorbed_weights_are_copied_not_refused(dtype):
    layers = _launch_layers()
    layers[3] = _absorbed(_layer(experts_dtype=FNUZ, indexer=False), dtype=dtype)
    assert _model_reasons(layers) == []


# ------------------------------------------- the layers that run their own indexer
def _indexed(layer, **kw):
    """The layer's indexer as SGLang's ROCm indexer is on gfx942: wk and weights_proj
    apart, keys cached LayerNorm'd, rotated and Hadamard-transformed with ue8m0
    scales (no gfx950 fused indexer, no AITER fused FP8 writer)."""
    from sglang.srt.layers.layernorm import LayerNorm

    ind = layer.self_attn.indexer
    ind.use_gfx950_fused_indexer = False
    ind.use_dsa_indexer_fusion = False
    ind.use_aiter_fused_fp8_writer = False
    ind.apply_hadamard = True
    ind.scale_fmt = "ue8m0"
    ind.fp4_index_k = False
    ind.skip_rope = False
    ind.is_neox_style = False
    ind.num_init_tokens = ind.num_local_tokens = 0
    ind.k_norm = LayerNorm(128, dtype=torch.bfloat16)
    for name, value in kw.items():
        setattr(ind, name, value)
    return layer


def _launch_layers():
    """GLM-5.3 as SGLang loads it on gfx942 (FNUZ), every layer one a launch runs."""
    dense = [_indexed(_absorbed(_dense_layer(dtype=FNUZ))) for _ in range(3)]
    moe = [
        _absorbed(_layer(experts_dtype=FNUZ, indexer=i % 4 == 2)) for i in range(3, 78)
    ]
    return dense + [_indexed(m) if m.self_attn.indexer is not None else m for m in moe]


def _model_reasons(layers, preshuffle=True):
    """``A.model_reasons`` at TP8, AITER's preshuffled paged MQA on or off."""
    import sglang.srt.layers.attention.dsa.utils as dsa_utils

    with mock.patch.object(
        dsa_utils, "aiter_can_use_preshuffle_paged_mqa", lambda: preshuffle
    ):
        return A.model_reasons(_model(layers), GLM53, 8)


def test_the_layers_that_run_their_indexer_launch_too():
    layers = _launch_layers()
    assert A.indexer_layers(layers) == [0, 1, 2] + list(range(6, 78, 4))
    assert _model_reasons(layers) == []
    # every layer a launch, by kind in step order: layer 0 is a dense launch
    kinds = A.launch_kinds(layers)
    assert list(kinds) == ["dense", "index", "shared"]
    assert kinds["dense"] == [0, 1, 2] and kinds["index"] == list(range(6, 78, 4))
    assert len(kinds["shared"]) == 57
    # layer 0 from the step's tokens: a kind of its own, ahead of the dense layers'
    tokens = A.launch_kinds(layers, from_tokens=True)
    assert list(tokens) == ["embed", "dense", "index", "shared"]
    assert tokens["embed"] == [0] and tokens["dense"] == [1, 2]
    assert tokens["index"] == kinds["index"] and tokens["shared"] == kinds["shared"]


# ------------------------------------------------- layer 0 from the step's tokens
# the TP size and the rank whose shards ``_vocab_module`` stands for
TP, RANK = 8, 1


def _served(emb=None, head=None, layers=None):
    """The model with its vocabulary shards: plain ones unless given."""
    model = _model(_launch_layers() if layers is None else layers)
    model.model.embed_tokens = _vocab_module(TP) if emb is None else emb
    model.lm_head = _vocab_module(TP) if head is None else head
    return model


def test_layer_0_starts_from_the_tokens_where_a_launch_reads_the_embedding():
    assert A.embed_reasons(_served(), TP, RANK) == []
    # an embedding shard a launch cannot read in place is a reason, not a refusal
    assert A.FROM_TOKENS is False
    for bad, said in (
        (_vocab_module(TP, padding=64), "no added or padded rows"),
        (_vocab_module(TP, added=8), "no added or padded rows"),
        (_vocab_module(TP, rank=2), "equal vocabulary shards in rank order"),
        (_vocab_module(TP, method="Fp8LinearMethod"), "needs an unquantized input"),
        (_vocab_module(4), "sharded over the TP group"),
    ):
        (why,) = A.embed_reasons(_served(emb=bad), TP, RANK)
        assert why.startswith("the input embedding: ") and said in why, why
    f32 = _vocab_module(TP)
    f32.output_dtype = torch.float32
    assert A.embed_reasons(_served(emb=f32), TP, RANK) == [
        "the input embedding: needs the input embedding in its weight's dtype"
    ]


def test_layer_0_from_the_tokens_reads_as_many_rows_as_the_tail():
    # the launch takes one count of vocabulary rows a rank: the LM head's
    head = _vocab_module(TP)
    head.weight = torch.zeros(32, head.weight.shape[1], dtype=torch.bfloat16)
    assert A.embed_reasons(_served(head=head), TP, RANK) == [
        "the input embedding's shard holds 64 rows, the LM head's 32"
    ]


def test_layer_0_from_the_tokens_is_a_dense_layer_that_runs_its_indexer():
    said = ["layer 0 is not a dense layer that runs its indexer"]
    layers = _launch_layers()
    layers[0] = _indexed(_absorbed(_layer(experts_dtype=FNUZ)))
    assert A.embed_reasons(_served(layers=layers), TP, RANK) == said
    layers[0] = _absorbed(_dense_layer(indexer=False, dtype=FNUZ))
    assert A.embed_reasons(_served(layers=layers), TP, RANK) == said


def test_the_index_cache_must_be_sglangs_preshuffled_pages():
    assert _model_reasons(_launch_layers(), preshuffle=False) == [
        "SGLang's index key cache is not in 64-token pages of 16 x 16 tiles (AITER's "
        "preshuffled paged MQA is off)"
    ]


@pytest.mark.parametrize(
    "change, said",
    [
        (dict(use_dsa_indexer_fusion=True), "merges wk and weights_proj"),
        (dict(use_aiter_fused_fp8_writer=True), "without the Hadamard transform"),
        (dict(apply_hadamard=False), "caches keys without the Hadamard transform"),
        (dict(fp4_index_k=True), "caches MXFP4 keys"),
        (dict(scale_fmt=None), "key scales are None, not 'ue8m0'"),
        (dict(skip_rope=True), "does not rotate keys with the interleaved RoPE"),
        (dict(is_neox_style=True), "does not rotate keys with the interleaved RoPE"),
        (dict(num_init_tokens=4), "masks init / local tokens"),
        (dict(num_local_tokens=4), "masks init / local tokens"),
        (dict(k_norm=torch.nn.Identity()), "k norm is not a LayerNorm"),
    ],
)
def test_a_launch_shares_only_the_key_cache_sglang_keeps_on_gfx942(change, said):
    layers = _launch_layers()
    _indexed(layers[10], **change)
    reasons = _model_reasons(layers)
    assert len(reasons) == 1 and reasons[0].startswith("the indexer of layer 10: ")
    assert said in reasons[0], reasons


def test_indexer_reasons_name_the_tensors_a_launch_cannot_read():
    layers = _launch_layers()
    # an OCP dense MLP (not what SGLang holds on gfx942), slices a rank cannot hold,
    # a dense layer without its indexer
    layers[0] = _indexed(_absorbed(_dense_layer()))
    layers[1] = _indexed(_absorbed(_dense_layer(inter=1600, dtype=FNUZ)))
    layers[2] = _absorbed(_dense_layer(indexer=False, dtype=FNUZ))
    # an indexer layer's experts, absorbed weights and row-major projections
    layers[6] = _indexed(_absorbed(_layer(experts_dtype=OCP)))
    layers[10] = _indexed(_absorbed(_layer(experts_dtype=FNUZ), heads=16))
    layers[14] = _indexed(_absorbed(_layer(experts_dtype=FNUZ, shuffled=False)))
    layers[18] = _indexed(_absorbed(_layer(experts_dtype=FNUZ)))
    layers[18].self_attn.indexer.wk = SimpleNamespace(
        weight=SimpleNamespace(dtype=FNUZ)
    )
    layers[22] = _indexed(_absorbed(_layer(experts_dtype=FNUZ)))
    layers[22].mlp = _mxfp4_moe()
    # and a layer that reuses a top-k, named in the same list
    layers[3] = _moe(experts_dtype=OCP)
    reasons = _model_reasons(layers)
    joined = " | ".join(reasons)
    for want in (
        "layer 0: dense MLP: needs gate_up_proj weight as contiguous "
        "torch.float8_e4m3fnuz",
        "layer 1: dense MLP: needs its 1600 intermediates a rank as at most 9 slices "
        "of 256",
        "layer 2: a dense layer without its indexer",
        "layer 3: needs block-FP8, MXFP4 or bf16 experts, got torch.float8_e4m3fn",
        "layer 6: needs block-FP8, MXFP4 or bf16 experts, got torch.float8_e4m3fn",
        "layer 10: needs w_kc [8, 192, 512] and w_vc [8, 512, 256], got (16, 192, 512)",
        "layer 22: MXFP4 experts: gfx942 has no scaled FP4 MFMA",
        "fused_qkv_a_proj_with_mqa of layer 14: needs AITER's (16, 16) FP8 layout",
        "indexer.wk of layer 18: needs AITER's (16, 16) FP8 layout",
    ):
        assert want in joined, joined
    assert len(reasons) == 9, reasons


def test_check_mode_counts_a_step_s_keys_on_the_launch_s_scores_on_gfx942_alone():
    # gfx942's admission asks check mode for the count on the launch's own scores
    # (``check.compare``); gfx950's does not, and keeps the keys SGLang selects that a
    # row lacks
    from sgl_amd_mono.glm53.gfx950 import admission as gfx950

    assert A.OWN_KEYS_FROM_SCORES is True
    assert getattr(gfx950, "OWN_KEYS_FROM_SCORES", False) is False


def test_check_mode_reads_sglangs_dense_mlp_off_the_stream_on_gfx942_alone():
    # gfx942's admission asks check mode to read SGLang's dense MLP output off the
    # stream as it reads the launch's (``check.dense_excess``); gfx950's does not. The
    # ratio the check then reports has the bound of the one it stands in for, and
    # SGLang's own distance read that way has none
    from sgl_amd_mono.glm53 import check
    from sgl_amd_mono.glm53.gfx950 import admission as gfx950
    from sgl_amd_mono.glm53.spec import NUMERICS

    assert A.STOCK_OFF_THE_STREAM is True
    assert getattr(gfx950, "STOCK_OFF_THE_STREAM", False) is False
    for out in ("stock_r_vs_fp32", "excess_sym"):
        assert out in check.REPORTED["dense"]
    bounds = NUMERICS.bounds
    assert bounds["dense.excess_sym.rel"] == bounds["dense.excess.rel"]
    assert "dense.stock_r_vs_fp32.rel" not in bounds


def _dense_rows(extra: float = 0.0):
    """A dense check's rows whose FFN input is sixteen times the MLP's output, so that
    the stream's bf16 step is the coarser one: the FFN input, SGLang's bf16 MLP
    output, the f32 MLP's, and a launch's output read off its stream, with an error of
    the launch's own of ``extra`` times the output added."""
    g = torch.Generator().manual_seed(0)
    f32 = torch.randn(4, 512, generator=g)
    a = (16 * torch.randn(4, 512, generator=g)).bfloat16()
    own = f32 + extra * torch.randn(4, 512, generator=g)
    mine = (a.float() + own).bfloat16().float() - a.float()
    return a, f32.bfloat16(), f32, mine


def test_an_mlp_output_off_the_stream_carries_the_residual_add_s_rounding():
    from sgl_amd_mono.glm53 import check

    a, stock, f32, mine = _dense_rows()
    read = check._off_the_stream(a, stock, torch.bfloat16)
    # a launch's output read off its stream is further from f32 than a bf16 MLP's own
    # output, and as far as that output read the same way
    assert check._rel(mine, f32) > 4 * check._rel(stock, f32)
    assert abs(check._rel(mine, f32) / check._rel(read, f32) - 1) < 0.1
    # nothing is rounded where there is no FFN input to add
    assert torch.equal(
        check._off_the_stream(torch.zeros_like(a), stock, torch.bfloat16),
        stock.float(),
    )


def _dense_excess(monkeypatch, caplog, off_the_stream: bool, extra: float):
    """``check.dense_excess`` on ``_dense_rows(extra)`` under an admission that sets
    ``STOCK_OFF_THE_STREAM`` or does not: the values it leaves, and the violations
    ``check._bounds`` logs for them."""
    import logging

    from sgl_amd_mono.glm53 import check
    from sgl_amd_mono.glm53.target import isa_module

    monkeypatch.setattr(
        isa_module("admission"), "STOCK_OFF_THE_STREAM", off_the_stream, raising=False
    )
    a, stock, f32, mine = _dense_rows(extra)
    values = {
        "dense.x_vs_fp32.rel": check._rel(mine, f32),
        "dense.stock_vs_fp32.rel": check._rel(stock, f32),
    }
    check.dense_excess(values, a, stock, f32, torch.bfloat16)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=check.__name__):
        check._bounds("layer 0", values)
    return values, [m for m in caplog.messages if "violation" in m]


def test_the_dense_check_holds_the_launch_to_sglang_read_off_the_stream(
    monkeypatch, caplog
):
    # where the admission asks (gfx942): a launch whose only distance to the f32 MLP
    # is the stream's rounding reads near 0, as SGLang's output read that way is as
    # far, and the ratio with SGLang's MLP's own output is not reported
    values, violations = _dense_excess(monkeypatch, caplog, True, 0.0)
    assert "dense.excess.rel" not in values
    assert values["dense.stock_r_vs_fp32.rel"] > 4 * values["dense.stock_vs_fp32.rel"]
    assert abs(values["dense.excess_sym.rel"]) < 0.1
    assert violations == []
    # an error of the launch's own several times that rounding is a violation
    values, violations = _dense_excess(monkeypatch, caplog, True, 0.1)
    assert values["dense.excess_sym.rel"] > 1
    (violation,) = violations
    assert "layer 0 dense.excess_sym.rel = " in violation and "bound 0.11" in violation


def test_the_dense_check_keeps_sglangs_own_output_where_the_isa_does_not_ask(
    monkeypatch, caplog
):
    # an ISA whose admission does not ask (gfx950) keeps the ratio with SGLang's
    # MLP's own output, under its own name and bound
    values, _ = _dense_excess(monkeypatch, caplog, False, 0.0)
    assert "dense.excess_sym.rel" not in values
    assert "dense.stock_r_vs_fp32.rel" not in values
    assert values["dense.excess.rel"] == pytest.approx(
        values["dense.x_vs_fp32.rel"] / values["dense.stock_vs_fp32.rel"] - 1
    )


def _dense_excess_at(monkeypatch, caplog, rows: int, excess: float):
    """``check.dense_excess`` on the first ``rows`` of ``_dense_rows()``, for a launch
    whose distance to the f32 MLP is ``1 + excess`` times SGLang's read off the stream:
    the values it leaves, and the violations ``check._bounds`` logs for them."""
    import logging

    from sgl_amd_mono.glm53 import check
    from sgl_amd_mono.glm53.target import isa_module

    monkeypatch.setattr(
        isa_module("admission"), "STOCK_OFF_THE_STREAM", True, raising=False
    )
    a, stock, f32 = (t[:rows] for t in _dense_rows()[:3])
    read = check._rel(check._off_the_stream(a, stock, torch.bfloat16), f32)
    values = {
        "dense.x_vs_fp32.rel": (1 + excess) * read,
        "dense.stock_vs_fp32.rel": check._rel(stock, f32),
    }
    check.dense_excess(values, a, stock, f32, torch.bfloat16)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=check.__name__):
        check._bounds("layer 0", values)
    return values, [m for m in caplog.messages if "violation" in m]


def test_a_step_of_one_row_has_a_bound_of_its_own_on_that_ratio(monkeypatch, caplog):
    # the ratio is taken over the step's rows and spreads as one over their root, so a
    # step of one row reports it under a name and a bound of its own
    from sgl_amd_mono.glm53 import check
    from sgl_amd_mono.glm53.spec import NUMERICS

    assert "excess_sym_1row" in check.REPORTED["dense"]
    bounds = NUMERICS.bounds
    # 0.113 is the largest a healthy one-row step read on 8 x MI300X; the dense
    # layers' FP8 activations a mantissa bit short read 0.77 on one row
    assert bounds["dense.excess_sym.rel"] < 0.113
    assert 0.113 < bounds["dense.excess_sym_1row.rel"] < 0.77
    values, violations = _dense_excess_at(monkeypatch, caplog, 1, 0.2)
    assert "dense.excess_sym.rel" not in values
    assert values["dense.excess_sym_1row.rel"] == pytest.approx(0.2)
    assert violations == []
    values, violations = _dense_excess_at(monkeypatch, caplog, 1, 0.25)
    (violation,) = violations
    assert "layer 0 dense.excess_sym_1row.rel = " in violation
    assert "bound 0.22" in violation
    # steps of more rows keep the name and the bound they had
    values, violations = _dense_excess_at(monkeypatch, caplog, 2, 0.12)
    assert "dense.excess_sym_1row.rel" not in values
    assert values["dense.excess_sym.rel"] == pytest.approx(0.12)
    (violation,) = violations
    assert "layer 0 dense.excess_sym.rel = " in violation and "bound 0.11" in violation


# ------------------------------------------------------- corners of the reasons
def test_a_reason_several_layers_share_counts_them_from_the_first():
    layers = _launch_layers()
    layers[4], layers[8] = _moe(shuffled=False), _moe(shuffled=False)
    (why,) = _model_reasons(layers)
    assert why.startswith("fused_qkv_a_proj_with_mqa of 2 layers from 4: needs AITER")
    # and so does one the indexer of every layer that runs it shares
    layers = _launch_layers()
    for i in A.indexer_layers(layers):
        _indexed(layers[i], use_aiter_fused_fp8_writer=True)
    (why,) = _model_reasons(layers)
    assert why.startswith("the indexer of 21 layers from 0: merges wk and weights_proj")


def test_an_mxfp4_dense_mlp_is_a_reason_of_the_indexer_layers():
    layers = _launch_layers()
    layers[1].mlp.gate_up_proj = SimpleNamespace(
        weight=torch.zeros(8, 4, dtype=torch.uint8),
        weight_scale=torch.zeros(8, 1, dtype=torch.uint8),
    )
    assert _model_reasons(layers) == [
        "layer 1: an MXFP4 dense MLP: gfx942 has no scaled FP4 MFMA"
    ]


def test_layer_0_from_the_tokens_reads_no_fewer_rows_than_the_tail():
    # the other side of the count above: an LM head shard of more rows than the
    # embedding's
    head = _vocab_module(TP)
    head.weight = torch.zeros(128, head.weight.shape[1], dtype=torch.bfloat16)
    assert A.embed_reasons(_served(head=head), TP, RANK) == [
        "the input embedding's shard holds 64 rows, the LM head's 128"
    ]


def test_the_checkpoint_is_fp8_whatever_its_block_size():
    blocks = {"quant_method": "quark", "weight_block_size": [128, 128]}
    other = SimpleNamespace(**{**vars(GLM53), "quantization_config": blocks})
    (why,) = A.config_reasons(CFG, other)
    assert "got quant_method 'quark', weight_block_size [128, 128]" in why


def test_the_layers_fp8_weights_are_in_one_layout():
    # the launches of a build read every layer's FP8 weights in one layout: AITER's
    # (16, 16) one, or row-major; the build refuses layers that differ
    from sgl_amd_mono.glm53 import spec

    def layers(*shuffled):
        return {
            i: SimpleNamespace(w=SimpleNamespace(shuffled=s))
            for i, s in enumerate(shuffled)
        }

    assert spec._fp8_layout(layers(True, True)) is True
    assert spec._fp8_layout(layers(False, False)) is False
    with pytest.raises(ValueError, match="FP8 layouts differ"):
        spec._fp8_layout(layers(True, False))


def test_the_dense_check_hands_its_excess_to_the_bounds(monkeypatch):
    # ``check.dense`` on stand-ins for what it reads off the launch: the values it
    # hands ``_bounds`` hold the ratio the ISA bounds. One it left out would pass
    # unseen: ``_bounds`` skips a name that has no value
    import sglang.srt.distributed.communication_op as comm
    import sglang.srt.runtime_context as runtime_context

    from sgl_amd_mono.glm53 import check
    from sgl_amd_mono.glm53.target import isa_module

    hidden, inter = isa_module("config").HIDDEN, 2
    g = torch.Generator().manual_seed(0)
    slices = {
        "ug": torch.randn(1, 2 * inter, hidden, generator=g),
        "dn": torch.randn(1, hidden, inter, generator=g),
    }

    class Mlp:
        gate_up_proj = SimpleNamespace(weight=SimpleNamespace(dtype=FNUZ))
        down_proj = SimpleNamespace(reduce_results=True)

        def __call__(self, x):
            return 0.5 * x.float()

    module = SimpleNamespace(
        mlp=Mlp(),
        self_attn=SimpleNamespace(o_proj=SimpleNamespace(reduce_results=True)),
        post_attention_layernorm=SimpleNamespace(weight=torch.ones(hidden)),
    )
    w = SimpleNamespace(
        mxfp4=False, w_ug="ug", s_ug=None, w_dn="dn", s_dn=None, shuffled=True
    )
    layer = SimpleNamespace(i=0, module=module, w=w)
    seen, rows_in = [], []

    def parts(runtime, w, S):
        return {
            "down": torch.zeros(S, hidden),
            "mid": torch.ones(1),
            "mid_ref": torch.ones(1),
        }

    monkeypatch.setattr(check, "ffn_input", lambda runtime, S: rows_in[-1][:S])
    monkeypatch.setattr(check, "dense_parts", parts)
    monkeypatch.setattr(check, "slices_f32", lambda w, s, shuffled: slices[w])
    monkeypatch.setattr(check, "launch_o_proj", lambda op, S: torch.zeros(S, hidden))
    monkeypatch.setattr(check, "attn_values", lambda o, ref, positions: {})
    monkeypatch.setattr(check, "_bounds", lambda where, v: seen.append(dict(v)))
    monkeypatch.setattr(comm, "tensor_model_parallel_all_reduce", lambda t: t)
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_rank=0)
    )
    symmetric = getattr(isa_module("admission"), "STOCK_OFF_THE_STREAM", False)
    for rows in (1, 2):
        a = torch.randn(rows, hidden, generator=g).bfloat16()
        rows_in.append(a)
        ref = {
            "o_proj": torch.zeros(rows, hidden),
            "mlp_in": torch.ones(rows, hidden).bfloat16(),
        }
        out = (a.float() + 0.25).bfloat16()
        check.dense(layer, SimpleNamespace(rt=None), ref, out, torch.arange(rows))
        values = seen[-1]
        assert {"dense.x_vs_fp32.rel", "dense.stock_vs_fp32.rel"} <= set(values)
        if not symmetric:
            assert "dense.excess.rel" in values
        elif rows == 1:
            assert "dense.excess_sym_1row.rel" in values
        else:
            assert "dense.excess_sym.rel" in values
    assert len(seen) == 2
