# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash gfx942 host runner on CPU: a MoE layer's op takes only experts
bound for its runtime's build (how many the card holds, their widths and the global
id of its first, which the launch takes as rank x experts), and none is made for a
sparse-attention layer. As on gfx950, the launch from the tokens keeps a captured
graph's step-input table apart from eager steps (CPU tensors stand in for the
step's), and a KDA launch refuses a state or verify scratch of another dtype than
its build's."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.glm53_flash.gfx942 import runner
from sgl_amd_mono.glm53_flash.gfx942.config import HC_MULT, HIDDEN
from sgl_amd_mono.glm53_flash.gfx942.layout import ROW_WORDS


def _key(**kw):
    """A build key as ``spec._build`` makes it on gfx942 at TP4 + EP4: the fields of
    ``kernel.FlashBuild`` the runner reads."""
    fields = dict(
        rows=8,
        tp=4,
        launches_per_step=1,
        inter=2048,
        shared_inter=512,
        experts=72,
        kda=False,
        dsa=False,
        dense=False,
        dense_shuffled=False,
        head=False,
        tokens=False,
        expert_fp8=False,
        kv_fp8=False,
        state_bf16=False,
        verify=6,
    )
    return SimpleNamespace(**{**fields, **kw})


def _experts(**kw):
    """A MoE layer's weights as ``weights.layer_weights`` binds them on card 1."""
    t = torch.zeros(1)
    shape = dict(experts=72, first_expert=72, inter=2048, shared_inter=512)
    return runner.FlashFfnWeights(*([t] * 14), **{**shape, **kw})


def test_a_moe_op_takes_only_experts_bound_for_its_runtime():
    rt = SimpleNamespace(key=_key(kda=True, expert_fp8=True), width=8, rank=1)
    op = runner.FlashLayerOp(rt, _experts(), 0, kda=object())
    assert op.w.first_expert == rt.rank * rt.key.experts
    for other in (
        # every expert at a TP slice's width (--ep-size 1)
        dict(experts=288, first_expert=288, inter=512),
        dict(inter=1024),
        # the whole shared expert
        dict(shared_inter=2048),
        # card 0's experts: the launch would index them as card 1's
        dict(first_expert=0),
    ):
        with pytest.raises(ValueError, match="on a runtime built for"):
            runner.FlashLayerOp(rt, _experts(**other), 0, kda=object())
    # and on another card's runtime
    card2 = SimpleNamespace(key=rt.key, width=8, rank=2)
    with pytest.raises(ValueError, match="from global id 72 on a runtime built for"):
        runner.FlashLayerOp(card2, _experts(), 0, kda=object())
    # MXFP4 experts have no launch on gfx942
    with pytest.raises(ValueError, match="experts .fp8 False. on another runtime"):
        runner.FlashLayerOp(rt, _experts(fp8=False), 0, kda=object())


def test_hand_built_experts_are_not_checked_against_the_build():
    # a kernel test hands the launch tensors it made itself, without the shape
    # ``weights.layer_weights`` records
    t = torch.zeros(1)
    rt = SimpleNamespace(key=_key(kda=True, expert_fp8=True), width=8, rank=1)
    op = runner.FlashLayerOp(rt, runner.FlashFfnWeights(*([t] * 14)), 0, kda=object())
    assert (op.w.experts, op.w.first_expert, op.w.inter, op.w.shared_inter) == (0,) * 4


def test_no_op_is_made_for_a_sparse_attention_layer():
    # gfx942 builds no sparse-attention launch (SGLang's own layer runs those layers):
    # the op refuses a runtime built for one, and such weights on any runtime
    reason = "gfx942 has no sparse-attention launch"
    for_dsa = SimpleNamespace(key=_key(dsa=True), width=8, rank=1)
    with pytest.raises(ValueError, match=reason):
        runner.FlashLayerOp(for_dsa, _experts(), 0)
    rt = SimpleNamespace(key=_key(kda=True, expert_fp8=True), width=8, rank=1)
    with pytest.raises(ValueError, match=reason):
        runner.FlashLayerOp(rt, _experts(), 0, kda=object(), dsa=object())
    # (the shared spec passes ``dsa=None`` for every layer it builds here)
    assert runner.FlashLayerOp(rt, _experts(), 0, kda=object(), dsa=None).kda


def test_a_launch_that_would_not_stay_resident_is_refused_at_build(monkeypatch):
    # the registers and the stack of a launch are known once it is compiled: the
    # runtime asks the kernel side right after the compile, which is at build
    from sgl_amd_mono.glm53_flash.gfx942 import kernel

    done = []

    def assert_resident(launch):
        done.append(("resident", launch))
        if launch == "a launch of 300 registers":
            raise AssertionError("gfx942: ... is not resident on 256 compute units")

    monkeypatch.setattr(runner, "compile_only", lambda launch: done.append(launch))
    monkeypatch.setattr(kernel, "assert_resident", assert_resident, raising=False)
    rt = object.__new__(runner.FlashRuntime)
    rt.launch = "a launch"
    rt.precompile()
    assert done == ["a launch", ("resident", "a launch")]
    rt.launch = "a launch of 300 registers"
    with pytest.raises(AssertionError, match="not resident on 256 compute units"):
        rt.precompile()


def _token_op():
    t = torch.zeros(1)
    dense = runner.FlashDenseWeights(*([t] * 8))
    embedding = runner.FlashEmbedding(weight=torch.zeros(8, 4), start=0, end=8)
    rt = SimpleNamespace(key=_key(kda=True, dense=True, tokens=True), width=8)
    return runner.FlashLayerOp(rt, dense, 0, kda=object(), embedding=embedding)


def _step(n):
    ids = torch.zeros(n, dtype=torch.int64)
    return {
        "ids": ids,
        "positions": ids.clone(),
        "out_cache_loc": ids.clone(),
        "req_pool_indices": ids.clone(),
        "slots": torch.zeros(8, dtype=torch.int32),
        "rows": torch.zeros(8, ROW_WORDS, dtype=torch.int32),
    }


def test_an_eager_step_never_rewrites_a_captured_table(monkeypatch):
    # a verify step of one request: 6 rows at width 8
    op, graph_step = _token_op(), _step(6)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    # the eager step before the capture makes the table; the capture reads it
    eager = op._step_table(graph_step)
    capturing[0] = True
    captured = op._step_table(graph_step)
    assert captured is eager
    held = captured.clone()
    # later eager steps of the same row count, on other tensors, take their own
    # tables; the captured one keeps its values
    capturing[0] = False
    for _ in range(3):
        other = op._step_table(_step(6))
        assert other is not captured
    assert torch.equal(captured, held)
    assert op._step_table(graph_step) is captured
    # only the latest uncaptured table of a row count is kept
    assert len(op.step_tabs) == 2
    # a capture of inputs no eager step used first cannot fill a table
    capturing[0] = True
    with pytest.raises(RuntimeError, match="no eager step used first"):
        op._step_table(_step(6))


def test_a_kda_launch_refuses_a_state_of_another_dtype_than_its_build():
    S = 8
    ins = (
        torch.zeros(S, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(S, HC_MULT, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(S, HC_MULT, 1),
        torch.zeros(S, HC_MULT, HC_MULT),
    )
    idx = torch.zeros(S, dtype=torch.int32)

    def launch(state_bf16, verify, rec, ir=None):
        key = _key(kda=True, expert_fp8=True, state_bf16=state_bf16, verify=verify)
        rt = SimpleNamespace(key=key, width=S, rank=1, outs=[(None,) * 4] * 2)
        op = runner.FlashLayerOp(rt, _experts(), 0, kda=object())
        state = runner.FlashKdaState(
            conv_state=torch.zeros(1, dtype=torch.bfloat16),
            rec_state=torch.zeros(1, dtype=rec),
            inter_rec=None if ir is None else torch.zeros(1, dtype=ir),
            inter_conv=None if ir is None else torch.zeros(1, dtype=torch.bfloat16),
        )
        op.launch(*ins, state=state, state_idx=idx)

    f32, bf16 = torch.float32, torch.bfloat16
    for built, rec in ((True, f32), (False, bf16)):
        with pytest.raises(ValueError, match="built for a .* KDA state"):
            launch(built, 1, rec)
    # the MTP verify step's scratch of 6 draft tokens
    for built, rec, ir in ((True, bf16, f32), (False, f32, bf16)):
        with pytest.raises(ValueError, match="built for a .* verify scratch"):
            launch(built, 6, rec, ir)
