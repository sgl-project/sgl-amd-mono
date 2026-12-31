# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4's own launches outside its layers, the step tables (``glm54/tables.py``) and
the loop's edges (``glm54/edge.py``), on the CPU in Triton's interpreter against the torch
ops they stand for."""

from types import SimpleNamespace

import pytest
import torch
import triton_interpreter

AXES = torch.tensor([0] * 8 + [1] * 12 + [2] * 12)


def _tables(S: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    P = 500
    cos_sin = torch.randn(P, 64, generator=g).bfloat16()
    # three-axis positions, one of them past the table's end
    mrope = torch.randint(0, P, (3, S + 2), generator=g)
    mrope[1, 0] = P + 40
    axis_map = AXES[torch.randperm(32, generator=g)]
    return cos_sin, mrope, axis_map


def _torch_rows(cos_sin, mrope, axis_map, S, W):
    at = mrope[:, :S].clamp(max=cos_sin.shape[0] - 1)[axis_map].T
    pair = torch.arange(32)
    cos, sin = torch.zeros(2, W, 32, dtype=torch.bfloat16)
    cos[:S], sin[:S] = cos_sin[at, pair], cos_sin[at, pair + 32]
    return cos, sin


@pytest.mark.parametrize("S,W", [(4, 4), (3, 4), (8, 8), (9, 12), (1, 2)])
def test_a_draft_step_s_factors_match_torch(S, W):
    triton_interpreter.run(__file__, "check_factors", S, W)


def check_factors(S, W):
    from sgl_amd_mono.glm54.tables import loop_rows

    cos_sin, mrope, axis_map = _tables(S, S)
    cos, sin = torch.full((2, W, 32), 7.0, dtype=torch.bfloat16)
    loop_rows(cos, sin, cos_sin, axis_map, mrope, S)
    want = _torch_rows(cos_sin, mrope, axis_map, S, W)
    assert torch.equal(cos, want[0]) and torch.equal(sin, want[1])


@pytest.mark.parametrize("mapped", [True, False])
@pytest.mark.parametrize(
    "S,W,per_req", [(4, 4, 4), (8, 8, 4), (6, 8, 3), (3, 4, 1), (2, 2, 2)]
)
def test_a_window_looked_up_is_sglang_s(S, W, per_req, mapped):
    triton_interpreter.run(__file__, "check_window", S, W, per_req, mapped)


def check_window(S, W, per_req, mapped):
    # against SGLang's own torch ops, on the window pool's map as its allocator makes it
    # (zeros, -1 last), or without one: positions before, inside and past the window, a
    # pad request, slots the window's pool has dropped
    from sglang.srt.layers.attention.dsa.dsa_loop import (
        _window_slot_ids,
        build_window_slots,
        window_offsets,
    )
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    from sgl_amd_mono.glm54.tables import WINDOW, WindowLookup, loop_rows

    g = torch.Generator().manual_seed(S * 10 + per_req)
    size, length, requests = 5000, 700, 5
    to_window = torch.cat([torch.zeros(size, dtype=torch.int64), torch.tensor([-1])])
    to_window[1:size] = torch.randperm(size - 1, generator=g) + 1
    to_window[torch.randint(1, size, (400,), generator=g)] = 0
    pool = object.__new__(SWAKVPool)
    pool.full_to_swa_index_mapping = to_window
    backend = SimpleNamespace(runner_ids=None, token_to_kv_pool=pool)
    req_to_token = torch.randint(
        1, size, (requests, length), generator=g, dtype=torch.int32
    )
    R = S // per_req
    req_rows = torch.randperm(requests, generator=g)[:R]
    starts = torch.tensor([3, 127, 400, 690])[:R]
    positions = (starts[:, None] + torch.arange(per_req)).reshape(-1)
    loc = torch.randint(1, size, (S,), generator=g)
    if R > 1:  # the last request is graph padding
        loc[-per_req:], positions[-per_req:], req_rows[-1] = 0, 0, 0
    valid = loc != 0
    slots = build_window_slots(
        req_to_token=req_to_token,
        rows=req_rows.repeat_interleave(per_req),
        positions=positions,
        valid_rows=valid,
        offsets=window_offsets(WINDOW, "cpu", leading_in_range=True),
    )
    want = _window_slot_ids(backend, slots, in_window=mapped).long()
    counts = torch.where(valid, (positions + 1).clamp(max=WINDOW), 0)

    cos_sin, mrope, axis_map = _tables(S, 2)
    cos, sin = torch.full((2, W, 32), 7.0, dtype=torch.bfloat16)
    window = torch.full((W, WINDOW + 1), 77, dtype=torch.int32)
    own = torch.full((W,), 77, dtype=torch.int64)
    bank = WindowLookup(
        req_to_token=req_to_token,
        req_rows=req_rows,
        tokens_per_req=per_req,
        out_cache_loc=loc,
        positions=positions,
        to_window=to_window if mapped else None,
    )
    assert bank.readable()
    loop_rows(cos, sin, cos_sin, axis_map, mrope, S, bank, window, own)
    factors = _torch_rows(cos_sin, mrope, axis_map, S, W)
    assert torch.equal(cos, factors[0]) and torch.equal(sin, factors[1])
    assert torch.equal(window[:S, :WINDOW].long(), want)
    assert torch.equal(window[:S, WINDOW].long(), counts)
    assert (window[S:, WINDOW] == 0).all() and (own[S:] == -1).all()
    assert torch.equal(own[:S], torch.where(valid, want[:, 0], -1))


def test_the_loop_s_edges_match_the_eager_ops():
    # SGLang's blend_cycle_output and damp_beta. The interpreter cuts a bf16 result where
    # the GPU rounds it, so the blends take values bf16 holds exactly; random ones run on
    # a GPU (test/kernels/test_glm54_kernels.py)
    blends, factors = triton_interpreter.run(__file__, "check_edges")
    assert blends == [True, True, True]
    assert max(factors) <= 4 * 2.0**-8  # bf16 steps of a factor in [0.5, 1)


def check_edges(W: int = 5, hidden: int = 192):
    from sgl_amd_mono.glm54.edge import gate_reason, loop_edge

    g = torch.Generator().manual_seed(3)
    first, second, last = torch.randint(-8, 9, (3, W, hidden), generator=g).bfloat16()
    beta = torch.tensor([0, 0.25, 0.5, 0.75, 1], dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=(0.05 * torch.randn(1, hidden, generator=g)).bfloat16(),
        bias=torch.tensor([0.4], dtype=torch.bfloat16),
    )
    assert gate_reason(gate) is None
    assert gate_reason(SimpleNamespace(weight=gate.weight.float(), bias=gate.bias))
    assert gate_reason(SimpleNamespace(weight=gate.weight, bias=None))

    def eager_beta(x):
        x = torch.nn.functional.rms_norm(x, (hidden,))
        x = torch.nn.functional.linear(x, gate.weight, gate.bias)
        return torch.sigmoid(x)[:, 0]

    kept, h = torch.zeros(2, W, hidden, dtype=torch.bfloat16)
    factor, next_factor = torch.zeros(2, W, dtype=torch.bfloat16)
    same, off = [], []
    loop_edge(first, None, None, gate, kept, factor)
    same.append(torch.equal(kept, first))
    off.append((factor - eager_beta(first)).abs().max().item())
    loop_edge(second, kept, beta, gate, h, next_factor)
    want = first + beta[:, None] * (second - first)
    same.append(torch.equal(h, want))
    off.append((next_factor - eager_beta(want)).abs().max().item())
    loop_edge(last, second, beta, None, kept, None)
    same.append(torch.equal(kept, second + beta[:, None] * (last - second)))
    return same, off
