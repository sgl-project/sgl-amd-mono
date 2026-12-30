# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.draft_commit`` against PyTorch on one GPU: the exact E4M3 bytes of all
five draft layers, and every slot that must stay untouched."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950.draft_commit import commit_fp8_prefix  # noqa: E402

# (requests, draft rows per request, whether some slots and positions are invalid)
CASES = {
    "first": (1, 8, False),
    "partial": (13, 4, False),
    "padded": (17, 8, False),
    "invalid_slots": (32, 8, True),
    "saturated": (128, 8, False),
}


def reference(kv, weights, cos_sin, positions, locations, lengths, keys, values, eps):
    """The five-layer write, unfused."""
    width = locations.shape[1]
    slots = locations.flatten()
    accepted = torch.arange(width, device=kv.device)[None, :] < lengths[:, None]
    valid = (accepted & (lengths[:, None] <= width)).flatten()
    valid &= (slots >= 0) & (slots < keys[0].shape[0])
    valid &= (positions >= 0) & (positions < cos_sin.shape[0])
    slots = slots[valid]
    raw_k, raw_v = kv[valid].reshape(-1, 5, 2, 128).unbind(2)
    norm = torch.nn.functional.rms_norm(raw_k.float(), (128,), eps=eps)
    norm = (norm * (1 + weights.float())).bfloat16()
    cos, sin = cos_sin[positions[valid], None].chunk(2, dim=-1)
    low, high, rest = norm.split((32, 32, 64), dim=-1)
    rotated = torch.cat((low * cos - high * sin, high * cos + low * sin, rest), dim=-1)
    for planes, x in ((keys, rotated), (values, raw_v)):
        cast = x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        for i, plane in enumerate(planes):
            plane.view(torch.uint8)[slots, 0] = cast[:, i]


@pytest.mark.parametrize("requests,width,invalid", CASES.values(), ids=CASES)
def test_matches_pytorch(requests, width, invalid):
    rows = requests * width
    capacity = rows + 16
    rng = torch.Generator(device="cuda").manual_seed(71)
    kwargs = dict(device="cuda", generator=rng)
    kv = torch.randn((rows, 5, 2, 128), **kwargs).bfloat16()
    # Vary row and layer RMS while keeping the reduction exact. Large V
    # magnitudes also check saturation on both sides of the FP8 range.
    k = kv[:, :, 0]
    k.copy_(k.sign() * torch.arange(1, 6, device="cuda")[None, :, None])
    kv[:, :, 1].mul_(512)
    weights = torch.randn((5, 128), **kwargs).bfloat16()
    angles = torch.randn((capacity, 32), **kwargs)
    trig = torch.cat((angles.cos(), angles.sin()), dim=1).bfloat16()
    positions = torch.randperm(capacity, **kwargs)[:rows]
    slots = torch.randperm(capacity, **kwargs)[:rows].view(requests, width)
    lengths = torch.arange(requests, device="cuda", dtype=torch.int32) + width
    lengths %= width + 1
    if invalid:
        slots[0, 0], slots[0, 1] = -1, capacity
        positions[2], positions[3] = -1, capacity
        lengths[2], lengths[3] = -1, width + 1
    args = (kv.flatten(1), weights, trig, positions, slots, lengths)

    planes = torch.full((10, capacity, 1, 128), 0xCD, dtype=torch.uint8, device="cuda")
    actual = planes.view(torch.float8_e4m3fn)
    expected = actual.clone()
    reference(*args, expected[:5].unbind(), expected[5:].unbind(), 1e-5)
    commit_fp8_prefix(*args, actual[:5].unbind(), actual[5:].unbind(), 1e-5)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
