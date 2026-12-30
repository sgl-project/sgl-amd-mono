# SPDX-License-Identifier: Apache-2.0
"""Exercise the first partial workgroup and both served output layouts."""

CASES = {"bf16": (1537, False), "packed": (2048, True)}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.gfx950.sparse_attention import nvfp4_sparse_prefill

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
    nvfp4_sparse_prefill(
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
    )
    if pack:
        assert torch.isnan(out).all()
    actual = unpack_rows(dst) if pack else out.float()
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)
