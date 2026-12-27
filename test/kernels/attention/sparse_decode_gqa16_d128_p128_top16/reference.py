# SPDX-License-Identifier: Apache-2.0
"""Construct one-layer NVFP4 slabs without a serving runtime."""


class Cache:
    num_heads = 1
    page_size = 128

    def __init__(self, side):
        pages = side.shape[0]
        self.payload = side[:, :8192].view(pages, 1, 128, 64)
        self.scales = side[:, 8192:].view(pages, 1, 128, 8)

    def payload_strides(self):
        return self.payload.stride()[:3]

    def scale_strides(self):
        return self.scales.stride()[:3]


def inputs(rows, device):
    import torch

    slab = torch.zeros((16, 18432), dtype=torch.uint8, device=device)
    k, v = Cache(slab[:, :9216]), Cache(slab[:, 9216:])
    k.scales.fill_(0x38)
    v.scales.fill_(0x38)
    queries = torch.zeros((rows, 16, 128), dtype=torch.bfloat16, device=device)
    pages = torch.arange(16, dtype=torch.int32, device=device)
    selected = pages.repeat(1, rows, 1)
    lengths = torch.full((rows,), 2048, dtype=torch.int32, device=device)
    slots = torch.zeros_like(lengths)
    table = torch.arange(2048, dtype=torch.int32, device=device).unsqueeze(0)
    return (queries, k, v, table, lengths, slots, 128, selected, 128**-0.5, 1.0)


def fill_pages(v, sign):
    # Unit E4M3 scales, all E2M1 payloads either +1 or -1. With zero Q, the
    # exact output is the mean of all V rows regardless of the page order.
    v.payload.fill_(0x22 if sign == 1 else 0xAA)


def select(scores, live):
    import torch

    valid = scores[..., :live]
    reversed_ids = valid.flip(-1).argsort(descending=True, stable=True)[..., :16]
    chosen = (live - 1 - reversed_ids).int()
    return torch.nn.functional.pad(chosen, (0, 16 - chosen.shape[-1]), value=-1)
