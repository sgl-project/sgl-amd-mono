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
from sgl_amd_mono.minimax_m31.gfx950.tables import CONCAT, HIDDEN, OUT, TAPS
from sgl_amd_mono.minimax_m31.ops.gemm import concat_linear  # noqa: E402
from sgl_amd_mono.minimax_m31.ops.gemm import prepare_concat_linear  # noqa: E402


def reference(taps, weight):
    """Exact in float64, then rounded once to bf16."""
    x = torch.cat([t.double() for t in taps], dim=-1)
    return (x @ weight.double().T).to(torch.bfloat16)


# both sides of every schedule boundary, then a call that has to be split
EDGES = sorted({r for e in CONCAT for r in (e.first, e.last)})


def _integers(shape, bound, gen):
    x = torch.randint(-bound, bound + 1, shape, device="cuda", generator=gen)
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("rows", [*EDGES, concat_linear.MAX_ROWS + 17])
def test_matches_pytorch(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    weight = _integers(concat_linear.WEIGHT_SHAPE, 3, gen)
    # each tap is a slice of a wider tensor, and the rows past it hold NaN
    wide = [_integers((rows + 1, HIDDEN + 8), 3, gen) for _ in range(TAPS)]
    for x in wide:
        x[rows:] = float("nan")
    taps = [x[:rows, :HIDDEN] for x in wide]
    guard = torch.full((rows + 2, OUT), 7.0, dtype=torch.bfloat16, device="cuda")

    linear = prepare_concat_linear(weight)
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
    weight = _integers(concat_linear.WEIGHT_SHAPE, 3, gen)
    linear.reload(weight)
    graph.replay()
    assert torch.equal(out, reference(taps, weight))


def _taps(rows, **kw):
    return [torch.empty(rows, 6144, dtype=torch.bfloat16, **kw) for _ in range(5)]


def test_output_cannot_overwrite_a_later_chunk():
    n = concat_linear.MAX_ROWS + 1
    weight = torch.zeros(
        concat_linear.WEIGHT_SHAPE, dtype=torch.bfloat16, device="cuda"
    )
    weight[0, 0] = 1
    linear = prepare_concat_linear(weight)
    buf = weight.new_zeros(n * (HIDDEN + OUT))
    tap = buf[: n * HIDDEN].view(n, HIDDEN)
    tap[-1, 0] = 1
    taps = [tap] * TAPS
    out = buf.narrow(0, concat_linear.MAX_ROWS * HIDDEN, n * OUT).view(n, OUT)
    assert linear.blocker(taps, out) == "out overlaps tap 0"
    with pytest.raises(ValueError, match="overlaps"):
        linear(taps, out)
    assert tap[-1, 0] == 1
    assert linear.blocker(taps, buf[tap.numel() :].view_as(out)) is None


def test_preserves_split_order():
    # Combining the last two terms separately rounds the unit away in FP32.
    weight = torch.zeros(
        concat_linear.WEIGHT_SHAPE, dtype=torch.bfloat16, device="cuda"
    )
    weight[:, 0] = 2**26
    weight[:, 1920] = -(2**26)
    weight[:, 1952] = 1
    tap = weight.new_ones((257, HIDDEN))
    linear = prepare_concat_linear(weight)
    assert (linear([tap] * TAPS) == 1).all()


def test_serves_every_row_count():
    assert gap(CONCAT, concat_linear.MAX_ROWS) is None


def test_refuses_a_weight_without_touching_it():
    weight = torch.ones(1536, 30720)
    assert "bf16" in prepare_concat_linear(weight)
    assert "30720" in prepare_concat_linear(weight[:, 1:].bfloat16())
    assert (weight == 1).all()


def test_says_why_a_call_cannot_run():
    linear = prepare_concat_linear(
        torch.empty(1536, 30720, dtype=torch.bfloat16, device="meta")
    )
    assert isinstance(linear, concat_linear.ConcatLinear)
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


def _wide(rows, width):
    return [
        torch.empty(rows, width, dtype=torch.bfloat16, device="meta") for _ in range(5)
    ]
