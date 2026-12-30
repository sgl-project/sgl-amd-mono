# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.lm_head`` against PyTorch on one GPU: one of four vocabulary shards,
with BF16 weights for the target and MXFP8 weights for the draft. The products are small
integers, so every partial sum is exact in fp32 and any order gives the same bits."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.ops import lm_head  # noqa: E402
from sgl_amd_mono.minimax_m31.ops import lm_head_kernel as stage  # noqa: E402

N, K = 50016, 6144
# a partial tile, then the wide one
ROWS = (7, 193)


def reference_bf16(x, w):
    """The product in fp64, rounded once to bf16."""
    return (x.double() @ w.double().T).bfloat16()


def reference_quantize(x):
    """Round BF16 blocks of 32 to E4M3FN with one E8M0 byte per block."""
    blocks = x.reshape(x.shape[0], -1, 32)
    peak = (blocks.view(torch.int16).int() & 0x7FFF).amax(dim=-1)
    byte = ((peak >> 7) - 8 + ((peak & 127) > 96)).clamp_min(0)
    divisor = (byte.clamp_min(1) << 23).view(torch.float32)
    codes = (blocks.float() / divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.reshape_as(x), byte.byte()


def reference_mxfp8(x, w):
    """Quantize both operands, accumulate in FP32 and round once to BF16."""

    def rounded(t):
        codes, scale = reference_quantize(t)
        factors = (scale.int() << 23).view(torch.float32)
        blocks = codes.float().reshape(t.shape[0], -1, 32)
        return (blocks * factors.unsqueeze(-1)).reshape_as(t)

    return (rounded(x) @ rounded(w).T).bfloat16()


def _shard(pool, gen):
    # The full shard repeats a few rows in a random order, to keep the reference small.
    ids = torch.randint(len(pool), (N,), generator=gen, device="cuda")
    return ids, pool.index_select(0, ids)


@pytest.mark.parametrize("rows", ROWS)
def test_target_matches_pytorch(rows):
    gen = torch.Generator(device="cuda").manual_seed(184)

    def integers(count):
        return torch.randint(
            -3, 4, (count, K), device="cuda", generator=gen, dtype=torch.int8
        ).bfloat16()

    x, pool = integers(rows), integers(257)
    ids, weight = _shard(pool, gen)
    # the undecorated function compiles only this tile
    actual = lm_head.bf16_gemm_n50016_k6144.__wrapped__(
        x, lm_head.shuffle_weight(weight)
    )
    assert torch.equal(actual, reference_bf16(x, pool).index_select(1, ids))


@pytest.mark.parametrize("rows", ROWS)
def test_draft_matches_pytorch(rows):
    gen = torch.Generator(device="cuda").manual_seed(403)

    def integers(count):
        # a different scale for each block of 32
        shape = (count, K // 32, 32)
        values = torch.randint(
            -3, 4, shape, device="cuda", generator=gen, dtype=torch.int8
        )
        shift = torch.randint(
            3, (*shape[:2], 1), device="cuda", generator=gen, dtype=torch.int8
        )
        return (values << shift).view(count, K).bfloat16()

    x, pool = integers(rows), integers(257)
    ids, weight = _shard(pool, gen)
    actual = lm_head.mxfp8_gemm_n50016_k6144(x, lm_head.pack_mxfp8_weight(weight))
    assert torch.equal(actual, reference_mxfp8(x, pool).index_select(1, ids))


def test_captured_draft_survives_a_larger_batch():
    gen = torch.Generator(device="cuda").manual_seed(59)

    def integers(count):
        return torch.randint(
            -3, 4, (count, K), device="cuda", generator=gen, dtype=torch.int8
        ).bfloat16()

    x, pool = integers(7), integers(257)
    ids, weight = _shard(pool, gen)
    packed = lm_head.pack_mxfp8_weight(weight)
    out = lm_head.mxfp8_gemm_n50016_k6144(x, packed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lm_head.mxfp8_gemm_n50016_k6144(x, packed, out)
    lm_head.mxfp8_gemm_n50016_k6144(integers(1100), packed)
    # takes the graph's workspace if the larger batch replaced and freed it
    other = torch.zeros((1024, K), dtype=torch.uint8, device="cuda")
    x.copy_(integers(7))
    graph.replay()
    assert torch.equal(out, reference_mxfp8(x, pool).index_select(1, ids))
    assert not other.any()


def test_draft_quantizes_every_finite_magnitude():
    # Each one is a block maximum once, including the region with scale byte zero.
    bits = torch.arange(176 * (K // 32), device="cuda") % 0x7F80
    x = bits.short().view(torch.bfloat16).repeat_interleave(32).view(-1, K)
    codes, scales = reference_quantize(x)
    # 17 rows end in a partial tile, whose unused scale bytes must be zero
    for rows in (x.size(0), 17):
        tiles = (rows + 15) // 16
        q = torch.empty((rows, K), dtype=torch.uint8, device="cuda")
        s = torch.full((tiles, 12, 64), -1, dtype=torch.int32, device="cuda")
        stage.quantize_k6144(x[:rows], q, s)
        assert torch.equal(q, codes.view(torch.uint8)[:rows])
        padded = scales.new_zeros((tiles * 16, K // 32))
        padded[:rows] = scales[:rows]
        packed = padded.view(tiles, 16, 12, 4, 4).permute(0, 2, 4, 1, 3)
        assert torch.equal(s.view(torch.uint8), packed.reshape(tiles, 12, 256))
