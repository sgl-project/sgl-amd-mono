# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.residual`` against PyTorch on four GPUs: every decode row tier, eagerly
and from a captured graph. Each rank contributes a different power of two and each row
sums to one magnitude, so every bit of the result is known."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from minimax_m31.ranks import WORLD, run_ranks  # noqa: E402

from sgl_amd_mono.minimax_m31.gfx950 import residual  # noqa: E402

H, EPS = 6144, 1e-6
# The reductions take multiples of 4. These are both sides of every row range in
# `tables.py` and `residual.py`, eager or captured.
ROWS = (
    *(4, 8, 12, 16, 28, 32, 36, 40, 48, 52, 64, 68, 96, 100, 124, 128, 160, 164),
    *(224, 228, 256, 260, 384, 388, 448, 452, 512, 516, 640, 644, 768, 772, 832, 836),
    1024,
)
# From here a rank may return only the residual rows it reduced. A BF16 output then
# reaches the other ranks as INT8.
OWNED_FROM = 128


def reference(partials, res, weight):
    """(BF16 output, residual) of the summed partials, in fp64 and rounded once."""
    x = sum(p.double() for p in partials) + res.double()
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS)
    return (norm * (1 + weight.double())).bfloat16(), x.bfloat16()


def reference_int8(x):
    """BF16 after a round trip through INT8 with one BF16 scale per 32 channels."""
    blocks = x.float().reshape(x.shape[0], -1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (peak * (1 / 126.5)).bfloat16().float()
    codes = (blocks / scale).round().clamp(-127, 127)
    return (codes * scale).bfloat16().reshape_as(x)


def reference_quantize(x):
    """Round BF16 blocks of 32 to E4M3FN with one E8M0 byte per block."""
    blocks = x.reshape(x.shape[0], -1, 32)
    peak = (blocks.view(torch.int16).int() & 0x7FFF).amax(dim=-1)
    byte = ((peak >> 7) - 8 + ((peak & 127) > 96)).clamp_min(1)
    divisor = (byte << 23).view(torch.float32)
    codes = (blocks.float() / divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.reshape_as(x), byte.byte()


def _row_major(codes, scales):
    """Undo the 16x16 code tiles and the scale tiles of the next projection."""
    r = codes.shape[0]
    codes = codes.view(r // 16, H // 16, 16, 16).transpose(1, 2).reshape(r, H)
    r = scales.shape[0]
    scales = scales.view(r // 32, H // 256, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2)
    return codes, scales.reshape(r, H // 32)


def _inputs(mode, rows, sign):
    """(this rank's keywords, the four partials). ``sign`` varies by row and channel."""

    def contribution(rank):
        if mode != "slots":
            return dict(partial=sign * 2**rank)
        # four different slots and the shared expert add up to 2**rank
        slots = [sign * 2.0 ** (rank - 1 - s) for s in range(4)]
        return dict(slots=torch.stack(slots, 1), shared=sign * 2.0 ** (rank - 4))

    return contribution(dist.get_rank()), [sign * 2**r for r in range(WORLD)]


def _check(mode):
    rank, device = dist.get_rank(), torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(410)
    gains = torch.tensor([-0.5, 0, 0.25, 1.0], dtype=torch.bfloat16, device=device)
    weight = gains[torch.randint(4, (H,), generator=gen, device=device)]
    # only its shape is read: it selects the layout of the QKV projection
    gemm_weight = None if mode == "bf16" else torch.empty(2560, H, device="meta")
    op = residual.prepare(dist.group.WORLD, weight, EPS, SimpleNamespace(weights=None))
    assert not isinstance(op, str), op

    def verify(result, expected, rows, owned, where):
        out, res = result
        want, want_res = expected
        if owned:
            mine = slice(rank * rows // WORLD, (rank + 1) * rows // WORLD)
            res, want_res = res[mine], want_res[mine]
        assert torch.equal(res, want_res), (*where, "residual")
        if gemm_weight is None:
            want = reference_int8(want) if owned else want
            assert torch.equal(out, want), (*where, "output")
            return
        codes, scales = _row_major(*out)
        want_codes, want_scales = reference_quantize(want)
        assert torch.equal(scales[:rows], want_scales), (*where, "scales")
        assert torch.equal(
            codes[:rows].view(torch.uint8), want_codes.view(torch.uint8)
        ), (*where, "codes")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            op.warm_up()
            for rows in ROWS:
                sign = 2 * torch.randint(2, (rows, H), generator=gen, device=device) - 1
                # a different magnitude in each row
                magnitude = 2 ** (torch.arange(rows, device=device) % 5)
                sign = (sign * magnitude[:, None]).bfloat16()
                inputs, partials = _inputs(mode, rows, sign)
                # 1 + 2 + 4 + 8 from the ranks and 1 from here: each row is ±16 * magnitude
                res = sign.clone()
                expected = reference(partials, res, weight)
                for owned in (False, True) if rows >= OWNED_FROM else (False,):
                    where = (mode, rows, "owned" if owned else "full")

                    def run():
                        return op(
                            res,
                            weight,
                            EPS,
                            gemm_weight=gemm_weight,
                            owned_residual=owned,
                            **inputs,
                        )

                    assert op.blocker(res, weight, EPS, **inputs) is None
                    verify(run(), expected, rows, owned, (*where, "eager"))
                    graph = torch.cuda.CUDAGraph()
                    with op.capture(), torch.cuda.graph(graph, stream=stream):
                        result = run()
                    for x in (res, *inputs.values()):
                        x.neg_()
                    graph.replay()
                    negated = tuple(-x for x in expected)
                    verify(result, negated, rows, owned, (*where, "replay"))
                    for x in (res, *inputs.values()):
                        x.neg_()
    finally:
        op.close()


@pytest.mark.parametrize("mode", ("bf16", "mxfp8", "slots"))
def test_matches_pytorch(mode, tmp_path):
    run_ranks(tmp_path, _check, mode)
