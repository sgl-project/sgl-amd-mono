# SPDX-License-Identifier: Apache-2.0
"""Check byte-level E4M3 writes and untouched positions across all five layers."""

CASES = {
    "first": (1, 8, False),
    "partial": (13, 4, False),
    "padded": (17, 8, False),
    "invalid_slots": (32, 8, True),
    "saturated": (128, 8, False),
}


def inputs(case, device):
    import torch

    bs, width, invalid = case
    rows = bs * width
    capacity = rows + 16
    rng = torch.Generator(device=device).manual_seed(71)
    kwargs = dict(device=device, generator=rng)
    kv = torch.randn((rows, 5, 2, 128), **kwargs).bfloat16()
    # Vary row and layer RMS while keeping the reduction exact. Large V
    # magnitudes also check saturation on both sides of the FP8 range.
    k = kv[:, :, 0]
    k.copy_(k.sign() * torch.arange(1, 6, device=device)[None, :, None])
    kv[:, :, 1].mul_(512)
    weights = torch.randn((5, 128), **kwargs).bfloat16()
    angles = torch.randn((capacity, 32), **kwargs)
    trig = torch.cat((angles.cos(), angles.sin()), dim=1).bfloat16()
    positions = torch.randperm(capacity, **kwargs)[:rows]
    slots = torch.randperm(capacity, **kwargs)[:rows].view(bs, width)
    lengths = (torch.arange(bs, device=device, dtype=torch.int32) + width) % (width + 1)
    if invalid:
        slots[0, 0], slots[0, 1] = -1, capacity
        positions[2], positions[3] = -1, capacity
        lengths[2], lengths[3] = -1, width + 1
    args = (kv.flatten(1), weights, trig, positions, slots, lengths)
    planes = torch.full((10, capacity, 1, 128), 0xCD, dtype=torch.uint8, device=device)
    return args, planes.view(torch.float8_e4m3fn)


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.draft_prefix_commit_d128 import (
        commit_fp8_prefix,
    )

    from .reference import reference

    args, actual = inputs(case, device="cuda")
    expected = actual.clone()
    reference(*args, expected[:5].unbind(), expected[5:].unbind(), 1e-5)
    commit_fp8_prefix(*args, actual[:5].unbind(), actual[5:].unbind(), 1e-5)
    torch.testing.assert_close(
        actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
    )
