# SPDX-License-Identifier: Apache-2.0
"""Optional FP8 draft verification on an existing prefix cache."""

from .attention import draft_prefix_gqa16_d128 as prefix


def try_verify(
    *,
    q_extend,
    k_extend,
    v_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    o_out,
    k_scale,
    v_scale,
    sliding_window_size,
    l_ext,
    l_pad,
    att_out,
    att_lse,
    max_splits,
) -> bool:
    """Decline before writing output. A launched stage must finish or raise."""
    bs = qo_indptr.numel() - 1
    inputs = dict(
        bs=bs,
        q_extend=q_extend,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        sliding_window_size=sliding_window_size,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    if not prefix.can_serve(**inputs, l_ext=l_ext, l_pad=l_pad)[0]:
        return False

    # Both stages must agree on the split boundaries.
    launch = dict(
        att_out=att_out,
        att_lse=att_lse,
        num_splits=min(max_splits, prefix.choose_splits(bs)),
        sm_scale=sm_scale,
        balanced=True,
    )
    variant = prefix.VARIANTS["prefix16"]
    prefix.draft_prefix_stage1(**inputs, **launch, waves_per_eu=variant["s1_wpe"])
    prefix.draft_prefix_stage2(
        **launch,
        bs=bs,
        q_extend=q_extend,
        k_extend=k_extend,
        v_extend=v_extend,
        o_out=o_out,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        l_pad=l_pad,
        live_fp8=True,
        waves_per_eu=variant["s2_wpe"],
    )
    return True
