# SPDX-License-Identifier: Apache-2.0
"""Unfused five-layer draft KV write using only PyTorch."""


def reference(kv, weights, cos_sin, positions, locations, lengths, keys, values, eps):
    import torch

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
