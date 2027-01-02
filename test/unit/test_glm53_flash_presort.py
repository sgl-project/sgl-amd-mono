# SPDX-License-Identifier: Apache-2.0
"""The wide launch's sort handed to the block-FP8 experts (``glm53_flash/presort.py``),
on CPU: aiter's sort returns the launch's rows for the launch's own routing and output;
any other sort is left to aiter, with the reason. A stand-in aiter, then the installed
one, which launches nothing here."""

import sys
import types

import pytest
import torch
from sglang.srt.plugins.hook_registry import HookRegistry

from sgl_amd_mono.glm53_flash import presort

E, TOPK, M, DIM = 289, 9, 12, 4096
ROWS = ("sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids")
AITERS = "aiter's own sort"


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
    return AITERS


@pytest.fixture(autouse=True)
def _install_afresh():
    presort.install.cache_clear()
    HookRegistry.reset()
    yield
    presort.install.cache_clear()
    HookRegistry.reset()


def _aiter(monkeypatch, sort=_moe_sorting_impl):
    """A stand-in aiter: ``aiter.fused_moe`` and the module that defines the sort."""
    fused_moe = types.ModuleType("aiter.fused_moe")
    segment = types.ModuleType("aiter.moev2.segments.sort")
    fused_moe._moe_sorting_impl = segment._moe_sorting_impl = sort
    for module in (types.ModuleType("aiter"), fused_moe, segment):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return fused_moe, segment


def _launch():
    """A launch's routing (ids, weights), its zeroed output and its sort."""
    ids = torch.zeros(M, TOPK, dtype=torch.int32)
    wts = torch.ones(M, TOPK)
    out = torch.zeros(M, DIM, dtype=torch.bfloat16)
    aux = dict(
        sorted_token_ids=torch.arange(4, dtype=torch.int32),
        sorted_weights=torch.ones(4),
        sorted_expert_ids=torch.zeros(1, dtype=torch.int32),
        num_valid_ids=torch.tensor([16, M], dtype=torch.int32),
        topk_ids_ptr=ids.data_ptr(),
        topk_weights_ptr=wts.data_ptr(),
        M=M,
        block_m=16,
        num_experts=E,
        topk=TOPK,
        moe_buf_zeroed=True,
        moe_buf_ptr=out.data_ptr(),
    )
    return ids, wts, out, aux


def _sort(module, ids, wts, out, **change):
    """aiter's call of its sort in front of the block-FP8 kernels."""
    a = dict(
        topk_ids=ids,
        topk_weights=wts,
        num_experts=E,
        model_dim=DIM,
        moebuf_dtype=torch.bfloat16,
        block_size=16,
        expert_mask=None,
        num_local_tokens=None,
        dispatch_policy=0,
        use_opus=True,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        output=out,
    )
    a.update(change)
    args = [a.pop(name) for name in list(a)[:9]]
    return module._moe_sorting_impl(*args, **a)


@pytest.mark.parametrize("module", [0, 1], ids=["fused_moe", "segment"])
def test_the_launchs_routing_takes_the_launchs_rows(monkeypatch, module):
    module = _aiter(monkeypatch)[module]
    ids, wts, out, aux = _launch()
    with presort.injected(aux) as call:
        got = _sort(module, ids, wts, out)
    assert call["why"] is None
    assert len(got) == 5 and got[4] is out
    assert all(row is aux[name] for row, name in zip(got, ROWS))
    assert _sort(module, ids, wts, out) == AITERS  # outside the launch's call


@pytest.mark.parametrize(
    "change, why",
    [
        (dict(block_size=32), "block size 32"),
        (dict(topk_ids=torch.zeros(M, TOPK, dtype=torch.int32)), "another routing"),
        (dict(topk_weights=torch.ones(M, TOPK)), "another routing"),
        (dict(num_experts=E - 1), "another routing"),
        (dict(expert_mask=torch.ones(E)), "masked"),
        (dict(num_local_tokens=torch.ones(1)), "masked"),
        (dict(return_local_topk_ids=True), "not a plain sort"),
        (dict(accumulate=False), "not a plain sort"),
        (dict(output_aux=True), "not a plain sort"),
        (dict(output=None), "another output"),
        (dict(output=torch.zeros(M, DIM, dtype=torch.bfloat16)), "another output"),
    ],
)
def test_any_other_sort_is_aiters_and_says_why(monkeypatch, change, why):
    fused_moe, _ = _aiter(monkeypatch)
    ids, wts, out, aux = _launch()
    with presort.injected(aux) as call:
        assert _sort(fused_moe, ids, wts, out, **change) == AITERS
    assert why in call["why"]


def test_fewer_rows_of_the_same_buffers_are_another_routing(monkeypatch):
    fused_moe, _ = _aiter(monkeypatch)
    ids, wts, out, aux = _launch()
    with presort.injected(aux) as call:
        assert _sort(fused_moe, ids[: M - 1], wts[: M - 1], out) == AITERS
    assert call["why"] == "another routing"


def test_each_call_says_why_for_itself(monkeypatch):
    # aiter's block size follows the step's rows: a step's reason is not the next one's
    fused_moe, _ = _aiter(monkeypatch)
    ids, wts, out, aux = _launch()
    said = []
    for change in (dict(block_size=64), {}, dict(output=None), dict(block_size=64)):
        with presort.injected(aux) as call:
            _sort(fused_moe, ids, wts, out, **change)
        said.append(call["why"])
    with presort.injected(aux) as call:
        pass
    said.append(call["why"])
    assert said == [
        "block size 64",
        None,
        "another output",
        "block size 64",
        "aiter called no plain sort",
    ]


def test_a_sort_with_other_parameters_is_left_alone(monkeypatch):
    def sort(topk_ids, topk_weights, num_experts, block_size):
        return AITERS

    modules = _aiter(monkeypatch, sort)
    with presort.injected(_launch()[-1]) as call:
        assert all(module._moe_sorting_impl is sort for module in modules)
    assert call["why"].startswith("aiter's sort takes ('topk_ids',")


def test_the_hook_is_on_sglangs_registry_once(monkeypatch):
    _aiter(monkeypatch)
    for _ in range(2):
        with presort.injected(_launch()[-1]):
            pass
    assert HookRegistry.hook_counts() == {presort._SORT: 1}
    assert HookRegistry.applied_targets() == {presort._SORT}


def test_a_hook_that_came_too_late_says_so(monkeypatch):
    # SGLang applies a target's hooks once
    fused_moe, _ = _aiter(monkeypatch)
    HookRegistry.register(presort._SORT, lambda *args, **kwargs: None)
    HookRegistry.apply_hooks()
    ids, wts, out, aux = _launch()
    with presort.injected(aux) as call:
        assert _sort(fused_moe, ids, wts, out) == AITERS
    assert call["why"].startswith("no hook on aiter's sort: ")


def test_the_installed_aiter_takes_the_launchs_rows(monkeypatch):
    # its parameters, its modules and the call its fused_moe makes
    fused_moe = pytest.importorskip("aiter.fused_moe")
    sort = fused_moe._moe_sorting_impl
    for module in (fused_moe, sys.modules[sort.__module__]):
        for name in [n for n, v in vars(module).items() if v is sort]:
            monkeypatch.setattr(module, name, sort)  # put back what the hook rebinds
    ids, wts, out, aux = _launch()
    with presort.injected(aux) as call:
        got = fused_moe.moe_sorting(ids, wts, E, DIM, torch.bfloat16, 16, output=out)
    assert call["why"] is None
    assert all(row is aux[name] for row, name in zip(got, ROWS))
