# SPDX-License-Identifier: Apache-2.0
"""Cover the five TP4 prefill tiles and both output layouts."""

CASES = {
    "walk": (7, False),
    "pair": (257, False),
    "shared": (513, True),
    "triple": (1026, False),
    "quad": (1537, True),
}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.sparse_prefill_gqa16_d128_p128_top16 import (
        nvfp4_sparse_prefill,
    )

    from .reference import unpack_rows

    n, pack = case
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
