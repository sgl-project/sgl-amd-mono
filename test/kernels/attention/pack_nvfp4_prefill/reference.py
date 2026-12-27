# SPDX-License-Identifier: Apache-2.0
"""Byte-exact NVFP4 page layout independent of the device packer."""


def reference(src, slots, request_ids, lengths, page_req, page_pos):
    import torch

    row = page_req[::2].long()
    pos = page_pos[::2, None] * 64 + torch.arange(128, device=src.device)
    valid = pos < lengths[row, None]
    ids = slots[request_ids[row, None].long(), pos.masked_fill(~valid, 0)].long()
    ids %= src.size(0) * 128

    def gather(x):
        return x.reshape(-1, x.size(1) // 128)[ids].masked_fill(~valid[..., None], 0)

    key, ks, value, vs = [gather(t) for t in src.split([8192, 1024, 8192, 1024], dim=1)]
    n = row.numel()
    # K scales are laid out as 32-token x 2-scale tiles.
    ks = ks.view(n, 4, 4, 2, 4, 4, 2).permute(0, 1, 5, 2, 4, 3, 6)
    # In each eight-token group V carries the same feature of two tokens per byte.
    codes = torch.stack((value & 15, value >> 4), dim=-1).view(n, 16, 8, 128)
    codes = codes.transpose(2, 3).reshape(n, 8192, 2)
    v = codes[..., 0] | (codes[..., 1] << 4)
    return torch.cat(
        [x.flatten(1) for x in (key, ks, v, vs.transpose(1, 2))], dim=1
    ).view(n, 2, 128, 72)
