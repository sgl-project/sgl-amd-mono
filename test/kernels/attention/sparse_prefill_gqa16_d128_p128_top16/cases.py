# SPDX-License-Identifier: Apache-2.0
"""Cover the five prefill tiles, both output layouts and four KV heads."""

CASES = {
    "walk": (7, False),
    "pair": (257, False),
    "shared": (513, True),
    "triple": (1026, False),
    "quad": (1537, True),
}
# Tokens per KV head. The tile follows the queries of all four heads.
CASES |= {
    "four_heads_walk": (63, None),
    "four_heads_pair": (127, None),
    "four_heads_shared": (255, None),
    "four_heads_triple": (383, None),
    "four_heads_quad": (1025, None),
}


def _check_four_heads(n):
    """Each KV head must match a one-head call of the same tile, bit for bit."""
    from unittest import mock

    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.sparse_prefill_gqa16_d128_p128_top16 import (
        host,
    )

    run = host.nvfp4_sparse_prefill.__wrapped__
    gen = torch.Generator(device="cuda").manual_seed(n)

    def randint(low, high, shape, dtype=torch.int32):
        return torch.randint(
            low, high, shape, dtype=dtype, device="cuda", generator=gen
        )

    q = torch.randn((n, 64, 128), device="cuda", generator=gen).to(torch.bfloat16)
    # A page side holds the payload of all KV heads, then their E4M3 scales.
    side = randint(0, 256, (24, 2, 4 * 9216), torch.uint8)
    side[:, :, 4 * 8192 :] = randint(0x28, 0x40, (24, 2, 4 * 1024), torch.uint8)
    top = torch.rand((4, n, 20), device="cuda", generator=gen).argsort(-1)[..., :16]
    top = top.to(torch.int32)
    # Rows with fewer than 16 pages end in -1.
    live = randint(1, 17, (4, n, 1))
    top.masked_fill_(torch.arange(16, device="cuda") >= live, -1)
    table = torch.stack([torch.randperm(24, device="cuda")[:20] for _ in range(2)])
    table = table.to(torch.int32)
    ids = (torch.arange(n, device="cuda") >= n // 2).int()
    pos = randint(0, 20 * 128, (n,))
    options = dict(compute_dtype="fp16", lazy_rescale=True)
    out = torch.full_like(q, float("nan"))
    kv = side.view(24, 8, 128, 72)
    run(q, kv, top, table, ids, pos, 4, 128**-0.5, out, **options)
    tile = host._variant(4 * n)
    with mock.patch.object(host, "_variant", lambda _: tile):
        for h in range(4):
            payload = side[:, :, h * 8192 : (h + 1) * 8192]
            scales = side[:, :, 4 * 8192 + h * 1024 : 4 * 8192 + (h + 1) * 1024]
            page = torch.cat((payload, scales), dim=2).view(24, 2, 128, 72)
            query = q[:, 16 * h : 16 * (h + 1)].contiguous()
            expected = torch.full_like(query, float("nan"))
            one = top[h : h + 1].contiguous()
            run(query, page, one, table, ids, pos, 1, 128**-0.5, expected, **options)
            assert expected.isfinite().all() and expected.any()
            actual = out[:, 16 * h : 16 * (h + 1)]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.sparse_prefill_gqa16_d128_p128_top16 import (
        nvfp4_sparse_prefill,
    )

    from .reference import unpack_rows

    n, pack = case
    if pack is None:
        return _check_four_heads(n)
    q = torch.zeros((n, 16, 128), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2, 2, 128, 72), dtype=torch.uint8, device="cuda")
    # Physical page 0 is a decoy. Page 1 has zero K, unit V (E2M1 0x2,
    # E4M3 0x38), so every causal row reads a convex combination of ones.
    side = kv[1].view(2, -1)
    side[:, 8192:] = 0x38
    side[1, :8192] = 0x22
    top = torch.full((1, n, 16), -1, dtype=torch.int32, device="cuda")
    top[..., 0] = 0
    table = torch.ones((1, 1), dtype=torch.int32, device="cuda")
    ids = torch.zeros(n, dtype=torch.int32, device="cuda")
    positions = torch.arange(n, device="cuda", dtype=torch.int32) % 128
    out = torch.full_like(q, float("nan"))
    dst = torch.zeros((n, 2112), dtype=torch.uint8, device="cuda") if pack else None
    # Isolate each launcher from compile-only warmup of unrelated tile sizes.
    nvfp4_sparse_prefill.__wrapped__(
        q,
        kv,
        top,
        table,
        ids,
        positions,
        1,
        128**-0.5,
        out,
        pack_out=dst,
        compute_dtype="fp16",
        lazy_rescale=True,
    )
    if pack:
        assert torch.isnan(out).all()
    actual = unpack_rows(dst) if pack else out.float()
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)
