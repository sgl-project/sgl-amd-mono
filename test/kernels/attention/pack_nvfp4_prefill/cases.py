# SPDX-License-Identifier: Apache-2.0
"""Ragged NVFP4 pages, signed aliases and a full prefill chunk, for one KV head and four."""

CASES = {
    "single_token": ((1,), 32, 1),
    "ragged_tail": ((147, 128), 32, 1),
    "scale_tiles": ((7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129), 64, 1),
    "cached": ((4097, 8193, 1024), 32, 1),
    "chunk_32k": ((32768,), 64, 1),
    "four_heads_ragged": ((1, 147, 33, 128), 32, 4),
    "four_heads_chunk": ((8192, 4097), 64, 4),
}


def _inputs(case, device):
    import torch

    lengths, bits, heads = case
    n = len(lengths)
    pages = [(length + 127) // 128 for length in lengths]
    count, width = sum(pages), max(lengths)
    gen = torch.Generator(device=device).manual_seed(127)
    src = torch.randint(
        256, (count, 18432 * heads), dtype=torch.uint8, device=device, generator=gen
    )
    dtype = torch.int32 if bits == 32 else torch.int64
    # A nonzero row offset and padded table stride ensure the kernel can't
    # assume row-major physical request order or slot contiguity.
    table = torch.randint(
        -128 * count,
        128 * count,
        (n, width + 5),
        dtype=dtype,
        device=device,
        generator=gen,
    )
    table = table[:, 1 : 1 + width]
    requests = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=device)
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    req = torch.tensor(
        [r for r, p in enumerate(pages) for _ in range(p * 2)],
        dtype=torch.int32,
        device=device,
    )
    pos = torch.tensor(
        [i for p in pages for i in range(p * 2)], dtype=torch.int32, device=device
    )
    out = torch.empty((count, 2 * heads, 128, 72), dtype=torch.uint8, device=device)
    return (src, table, requests, lens, req, pos), out


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.pack_nvfp4_prefill import (
        pack_nvfp4_prefill,
    )

    from .reference import reference

    args, out = _inputs(case, "cuda")
    pack_nvfp4_prefill(*args, out=out)
    torch.testing.assert_close(out, reference(*args), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pack_nvfp4_prefill(*args, out=out)
    # Replay must follow the current slot mapping, even for partial pages.
    args[1].add_(1)
    out.fill_(255)
    graph.replay()
    torch.testing.assert_close(out, reference(*args), rtol=0, atol=0)
