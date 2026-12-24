# SPDX-License-Identifier: Apache-2.0
"""Byte-exact NVFP4 page layout independent of the device packer."""


def reference(src, slots, request_ids, lengths, page_req, page_pos):
    import torch

    row = page_req[::2].long()
    pos = page_pos[::2, None] * 64 + torch.arange(128, device=src.device)
    valid = pos < lengths[row, None]
    ids = slots[request_ids[row, None].long(), pos.masked_fill(~valid, 0)].long()
    ids %= src.size(0) * 128
    heads = src.size(1) // 18432

    def gather(x):
        x = x.view(-1, heads, 128, x.size(1) // (heads * 128)).transpose(1, 2)
        x = x.reshape(-1, *x.shape[2:])[ids].masked_fill(~valid[..., None, None], 0)
        # One row per page and KV head.
        return x.transpose(1, 2).flatten(0, 1)

    sizes = [size * heads for size in (8192, 1024, 8192, 1024)]
    key, ks, value, vs = [gather(t) for t in src.split(sizes, dim=1)]
    n = row.numel() * heads
    # K scales are laid out as 32-token x 2-scale tiles.
    ks = ks.view(n, 4, 4, 2, 4, 4, 2).permute(0, 1, 5, 2, 4, 3, 6)
    # In each eight-token group V carries the same feature of two tokens per byte.
    codes = torch.stack((value & 15, value >> 4), dim=-1).view(n, 16, 8, 128)
    codes = codes.transpose(2, 3).reshape(n, 8192, 2)
    v = codes[..., 0] | (codes[..., 1] << 4)
    sides = (key, ks, v, vs.transpose(1, 2))
    return torch.cat([x.reshape(row.numel(), -1) for x in sides], dim=1).view(
        -1, 2 * heads, 128, 72
    )
