# SPDX-License-Identifier: Apache-2.0
"""Check split dispatch and the draft cache contract without a GPU."""

import torch

from sgl_amd_mono.minimax_m31.gfx950 import draft_verify


def test_split_budget():
    assert [draft_verify.choose_splits(n) for n in (1, 8, 9, 32, 33, 64, 112)] == [
        32,
        32,
        16,
        16,
        15,
        8,
        4,
    ]


def test_prefix_scratch_width_and_format():
    kv = torch.empty((128, 1, 128), dtype=torch.float8_e4m3fn)
    args = dict(
        q_extend=torch.empty((7, 16, 128), dtype=torch.bfloat16),
        k_buffer=kv,
        v_buffer=kv,
        qo_indptr=torch.tensor([0, 7]),
        kv_indptr=torch.tensor([0, 128], dtype=torch.int32),
        kv_indices=torch.arange(128),
        bs=1,
        l_ext=7,
        sliding_window_size=4095,
    )
    assert draft_verify.can_serve(l_pad=8, **args) == (True, "")
    assert not draft_verify.can_serve(l_pad=4, **args)[0]
    assert not draft_verify.can_serve(l_pad=8, v_scale=0.5, **args)[0]
