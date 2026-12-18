"""GLM-5.3-Flash's launch sort handed to aiter's host sort (``glm53_flash/presort.py``)
on CPU, against a stand-in for ``aiter.fused_moe``: the wrapped entry returns the
launch's rows for the launch's own routing and output, names every mismatch and then
sorts as before, and an aiter whose entry takes other parameters is left alone."""

import sys
import types

import pytest
import torch

from sgl_amd_mono.glm53_flash import presort

E, TOPK, M, DIM = 289, 9, 12, 4096
AITERS = "aiter's own sort"


def _aiter(monkeypatch, same_parameters=True):
    """A stand-in ``aiter.fused_moe`` whose sorting entry records its calls."""
    calls = []
    if same_parameters:

        def _moe_sorting_impl(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus,
            return_local_topk_ids=False,
            accumulate=True,
            output_aux=False,
            output=None,
        ):
            calls.append(int(block_size))
            return AITERS

    else:

        def _moe_sorting_impl(topk_ids, topk_weights, num_experts, block_size):
            calls.append(int(block_size))
            return AITERS

    fm = types.ModuleType("aiter.fused_moe")
    fm._moe_sorting_impl = _moe_sorting_impl
    pkg = types.ModuleType("aiter")
    pkg.fused_moe = fm
    monkeypatch.setitem(sys.modules, "aiter", pkg)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fm)
    monkeypatch.setattr(presort, "_SAID", set())
    return fm, calls


def _launch():
    """A launch's routing, its sort rows and its zeroed output."""
    ids = torch.zeros(M, TOPK, dtype=torch.int32)
    wts = torch.ones(M, TOPK)
    out = torch.zeros(M, DIM, dtype=torch.bfloat16)
    views = dict(
        sorted_token_ids=torch.arange(4, dtype=torch.int32),
        sorted_weights=torch.ones(4),
        sorted_expert_ids=torch.zeros(1, dtype=torch.int32),
        num_valid_ids=torch.tensor([16, M], dtype=torch.int32),
        m_indices=torch.arange(4, dtype=torch.int32),
        reverse_sorted=torch.arange(M * TOPK, dtype=torch.int32),
    )
    return ids, wts, out, views


def _sort(fm, ids, wts, out, **change):
    """aiter's call of its sorting entry for a block-FP8 two-stage pipeline."""
    kw = dict(
        num_experts=E,
        model_dim=DIM,
        moebuf_dtype=torch.bfloat16,
        block_size=presort.BLOCK_M,
        expert_mask=None,
        num_local_tokens=None,
        dispatch_policy=0,
        use_opus=True,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        output=out,
    )
    kw.update(change)
    return fm._moe_sorting_impl(ids, wts, **kw)


def test_the_launchs_routing_takes_the_launchs_sort(monkeypatch):
    fm, calls = _aiter(monkeypatch)
    ids, wts, out, views = _launch()
    with presort.injected(views, ids, wts, out, E) as inj:
        got = _sort(fm, ids, wts, out)
    assert inj["used"] and calls == []
    assert inj["sorts"] == [(presort.BLOCK_M, None)]
    assert got[0] is views["sorted_token_ids"]
    assert got[1] is views["sorted_weights"]
    assert got[2] is views["sorted_expert_ids"]
    assert got[3] is views["num_valid_ids"]
    assert got[4] is out


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(block_size=32), "block_size 32"),
        (dict(num_experts=E - 1), f"experts {E - 1}"),
        (dict(expert_mask=torch.ones(E)), "expert_mask"),
        (dict(num_local_tokens=torch.ones(1)), "num_local_tokens"),
        (dict(return_local_topk_ids=True), "return_local True"),
        (dict(accumulate=False), "accumulate False"),
        (dict(output_aux=True), "output_aux True"),
        (dict(output=None), "launch-zeroed"),
        (dict(output=torch.zeros(M, DIM, dtype=torch.bfloat16)), "launch-zeroed"),
        (dict(moebuf_dtype=torch.float32), "launch-zeroed"),
        (dict(model_dim=DIM // 2), "launch-zeroed"),
    ],
)
def test_a_mismatch_is_named_and_aiter_sorts(monkeypatch, capsys, change, reason):
    fm, calls = _aiter(monkeypatch)
    ids, wts, out, views = _launch()
    with presort.injected(views, ids, wts, out, E) as inj:
        assert _sort(fm, ids, wts, out, **change) == AITERS
        assert _sort(fm, ids, wts, out, **change) == AITERS
    assert not inj["used"] and len(calls) == 2
    # the log names a reason once; the call reports each of its sorts
    assert len(inj["sorts"]) == 2
    assert all(bs == calls[0] and reason in why for bs, why in inj["sorts"])
    said = capsys.readouterr().out
    assert said.count("launch sort skipped") == 1 and reason in said


def test_each_call_reports_its_own_reason_when_the_block_size_changes(monkeypatch):
    """aiter sorting at another block size in one call says nothing about the next:
    a later BM = 16 call that misses reports its own reason, and one that matches
    takes the launch's sort."""
    fm, calls = _aiter(monkeypatch)
    ids, wts, out, views = _launch()
    with presort.injected(views, ids, wts, out, E) as other_block:
        assert _sort(fm, ids, wts, out, block_size=64) == AITERS
    with presort.injected(views, ids, wts, out, E) as missed:
        assert _sort(fm, ids, wts, out, output=None) == AITERS
    with presort.injected(views, ids, wts, out, E) as taken:
        assert _sort(fm, ids, wts, out)[0] is views["sorted_token_ids"]
    with presort.injected(views, ids, wts, out, E) as other_block_again:
        assert _sort(fm, ids, wts, out, block_size=64) == AITERS
    assert other_block["sorts"] == [(64, "block_size 64")]
    assert not other_block["used"]
    ((bs, why),) = missed["sorts"]
    assert bs == presort.BLOCK_M and "launch-zeroed" in why and not missed["used"]
    assert taken["sorts"] == [(presort.BLOCK_M, None)] and taken["used"]
    assert other_block_again["sorts"] == [(64, "block_size 64")]
    assert calls == [64, presort.BLOCK_M, 64]


@pytest.mark.parametrize("which", ["ids", "weights", "rows"])
def test_another_routing_is_aiters_to_sort(monkeypatch, capsys, which):
    fm, calls = _aiter(monkeypatch)
    ids, wts, out, views = _launch()
    other_ids = ids.clone() if which == "ids" else ids
    other_wts = wts.clone() if which == "weights" else wts
    if which == "rows":
        other_ids, other_wts = ids[: M - 1], wts[: M - 1]
    with presort.injected(views, ids, wts, out, E) as inj:
        assert _sort(fm, other_ids, other_wts, out) == AITERS
    assert not inj["used"] and len(calls) == 1
    assert "not the launch's" in inj["sorts"][0][1]
    assert "not the launch's" in capsys.readouterr().out


def test_outside_a_launchs_call_aiter_sorts(monkeypatch):
    fm, calls = _aiter(monkeypatch)
    ids, wts, out, views = _launch()
    with presort.injected(views, ids, wts, out, E):
        pass
    assert _sort(fm, ids, wts, out) == AITERS and len(calls) == 1


def test_the_entry_is_wrapped_once_and_again_when_replaced(monkeypatch):
    fm, _ = _aiter(monkeypatch)
    stock = fm._moe_sorting_impl
    presort.ensure_installed()
    ours = fm._moe_sorting_impl
    assert ours is not stock and ours.__wrapped__ is stock
    presort.ensure_installed()
    assert fm._moe_sorting_impl is ours
    # SGLang applying its own wrapper after ours
    fm._moe_sorting_impl = stock
    presort.ensure_installed()
    assert fm._moe_sorting_impl.__wrapped__ is stock


def test_an_entry_with_other_parameters_is_left_alone(monkeypatch, capsys):
    fm, calls = _aiter(monkeypatch, same_parameters=False)
    stock = fm._moe_sorting_impl
    ids, wts, out, views = _launch()
    with presort.injected(views, ids, wts, out, E) as inj:
        assert fm._moe_sorting_impl is stock
        assert fm._moe_sorting_impl(ids, wts, E, presort.BLOCK_M) == AITERS
    assert not inj["used"] and len(calls) == 1 and inj["sorts"] == []
    assert "launch sort off" in capsys.readouterr().out
