# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.concat_linear`` against PyTorch on one GPU. The inputs are small
integers: every partial sum is exact in fp32, so any summation order must give the same bits."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.common.operators import gap  # noqa: E402
from sgl_amd_mono.minimax_m31.gfx950 import concat_linear as op  # noqa: E402


def reference(taps, weight):
    """Exact in float64, then rounded once to bf16."""
    x = torch.cat([t.double() for t in taps], dim=-1)
    return (x @ weight.double().T).to(torch.bfloat16)


# both sides of every schedule boundary, then a call that has to be split
EDGES = sorted({r for e in op.SCHEDULE for r in (e.first, e.last)})


def _integers(shape, bound, gen):
    x = torch.randint(-bound, bound + 1, shape, device="cuda", generator=gen)
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("rows", [*EDGES, op.MAX_ROWS + 17])
def test_matches_pytorch(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    weight = _integers(op.WEIGHT_SHAPE, 3, gen)
    # each tap is a slice of a wider tensor, and the rows past it hold NaN
    wide = [_integers((rows + 1, op.HIDDEN + 8), 3, gen) for _ in range(op.TAPS)]
    for x in wide:
        x[rows:] = float("nan")
    taps = [x[:rows, : op.HIDDEN] for x in wide]
    guard = torch.full((rows + 2, op.OUT), 7.0, dtype=torch.bfloat16, device="cuda")

    linear = op.prepare(weight)
    assert not isinstance(linear, str), linear
    assert linear.blocker(taps, guard[1:-1]) is None
    linear(taps, out=guard[1:-1])
    assert torch.equal(guard[1:-1], reference(taps, weight))
    assert (guard[0] == 7).all() and (guard[-1] == 7).all(), "wrote outside out"

    # new weights reach a captured graph through the same storage
    out = torch.empty_like(guard[1:-1])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear(taps, out=out)
    weight = _integers(op.WEIGHT_SHAPE, 3, gen)
    linear.reload(weight)
    graph.replay()
    assert torch.equal(out, reference(taps, weight))


def _taps(rows, **kw):
    return [torch.empty(rows, 6144, dtype=torch.bfloat16, **kw) for _ in range(5)]


def test_output_cannot_overwrite_a_later_chunk():
    n = op.MAX_ROWS + 1
    weight = torch.zeros(op.WEIGHT_SHAPE, dtype=torch.bfloat16, device="cuda")
    weight[0, 0] = 1
    linear = op.prepare(weight)
    buf = weight.new_zeros(n * (op.HIDDEN + op.OUT))
    tap = buf[: n * op.HIDDEN].view(n, op.HIDDEN)
    tap[-1, 0] = 1
    taps = [tap] * op.TAPS
    out = buf.narrow(0, op.MAX_ROWS * op.HIDDEN, n * op.OUT).view(n, op.OUT)
    assert linear.blocker(taps, out) == "out overlaps tap 0"
    with pytest.raises(ValueError, match="overlaps"):
        linear(taps, out)
    assert tap[-1, 0] == 1
    assert linear.blocker(taps, buf[tap.numel() :].view_as(out)) is None


def test_preserves_split_order():
    # Combining the last two terms separately rounds the unit away in FP32.
    weight = torch.zeros(op.WEIGHT_SHAPE, dtype=torch.bfloat16, device="cuda")
    weight[:, 0] = 2**26
    weight[:, 1920] = -(2**26)
    weight[:, 1952] = 1
    tap = weight.new_ones((257, op.HIDDEN))
    linear = op.prepare(weight)
    assert (linear([tap] * op.TAPS) == 1).all()


def test_serves_every_row_count():
    assert gap(op.SCHEDULE, op.MAX_ROWS) is None


def test_refuses_a_weight_without_touching_it():
    weight = torch.ones(1536, 30720)
    assert "bf16" in op.prepare(weight)
    assert "30720" in op.prepare(weight[:, 1:].bfloat16())
    assert (weight == 1).all()


def test_warm_up_and_empty_batch():
    weight = torch.zeros(op.WEIGHT_SHAPE, dtype=torch.bfloat16, device="cuda")
    linear = op.prepare(weight)
    linear.warm_up()
    out = linear(_taps(0, device="cuda"))
    assert out.shape == (0, op.OUT) and out.dtype == torch.bfloat16


def test_says_why_a_call_cannot_run():
    linear = op.prepare(torch.empty(1536, 30720, dtype=torch.bfloat16, device="meta"))
    assert isinstance(linear, op.ConcatLinear)
    taps = _taps(3, device="meta")
    out = torch.empty(3, 1536, dtype=torch.bfloat16, device="meta")
    assert linear.blocker(taps) is None and linear.blocker(taps, out) is None
    assert "4 taps" in linear.blocker(taps[:4])
    assert "tap 4" in linear.blocker(taps[:4] + _taps(2, device="meta")[:1])
    assert "strides" in linear.blocker([x[:, :6144] for x in _wide(3, 6146)])
    assert "out is" in linear.blocker(taps, out[:2])
    assert "contiguous" in linear.blocker(taps, _wide(3, 6144)[0][:, :1536])
    with pytest.raises(ValueError, match="4 taps"):
        linear(taps[:4])
    with pytest.raises(ValueError, match="meta"):
        linear.warm_up()
    with pytest.raises(ValueError, match="meta"):
        linear(taps)


def _wide(rows, width):
    return [
        torch.empty(rows, width, dtype=torch.bfloat16, device="meta") for _ in range(5)
    ]
