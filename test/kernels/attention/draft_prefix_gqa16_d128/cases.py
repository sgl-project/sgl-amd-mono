# SPDX-License-Identifier: Apache-2.0
"""Exercise split prefix accumulation and draft verification together."""

CASES = {"short": (1, 63), "uneven": (5, 515), "window": (1, 4095)}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.gfx950 import draft_verify

    from .reference import mean_values

    batch, length = case
    splits = draft_verify.choose_splits(batch)
    window = 4095
    n = batch * 7
    q = torch.zeros((n, 16, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((batch * length, 1, 128), dtype=torch.float8_e4m3fn, device="cuda")
    # Use exact FP8 integers, varying both positions and channels. A nonzero
    # live extension makes errors in the prefix softmax weights observable.
    v = (torch.arange(k.numel(), device="cuda").view(k.shape) % 5).to(k.dtype)
    ke = torch.zeros((n, 1, 128), dtype=q.dtype, device="cuda")
    ve = torch.full_like(ke, 8)
    po = torch.arange(batch + 1, dtype=torch.int64, device="cuda") * 7
    pk = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * length
    ids = torch.arange(batch * length, dtype=torch.int64, device="cuda")
    scratch = torch.empty(
        (batch, 16, splits, 8, 128), dtype=torch.float32, device="cuda"
    )
    lse = torch.empty(scratch.shape[:-1], dtype=torch.float32, device="cuda")
    out = torch.full_like(q, float("nan"))
    shared = dict(
        bs=batch,
        num_splits=splits,
        q_extend=q,
        qo_indptr=po,
        kv_indptr=pk,
        att_out=scratch,
        att_lse=lse,
        sm_scale=128**-0.5,
        balanced=True,
    )
    draft_verify.draft_prefix_stage1(
        **shared,
        k_buffer=k,
        v_buffer=v,
        kv_indices=ids,
        sliding_window_size=window,
    )
    draft_verify.draft_prefix_stage2(
        **shared, k_extend=ke, v_extend=ve, o_out=out, live_fp8=True
    )
    expected = torch.cat(
        [mean_values(p, l, window) for p, l in zip(v.split(length), ve.split(7))]
    )
    # Final conversion to BF16 rounds the result by at most one ULP.
    torch.testing.assert_close(out.float(), expected, rtol=0.008, atol=0)
