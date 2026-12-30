# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.sparse_attention`` against PyTorch on one GPU: the NVFP4 page packer byte
for byte, the page selection with ties, and attention over unit values, which must return
exactly one whatever the weights are."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950.sparse_attention import (  # noqa: E402
    SparseDecodePlan,
    nvfp4_sparse_prefill,
    pack_nvfp4_prefill,
    select_top16,
)

# (prompt lengths, bits of a slot ID)
PACKS = {
    "single_token": ((1,), 32),
    "ragged_tail": ((147, 128), 32),
    "scale_tiles": ((7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129), 64),
    "cached": ((4097, 8193, 1024), 32),
    "chunk_32k": ((32768,), 64),
}
DECODE_ROWS = {"multi_split": 32, "single": 240, "tail": 264, "group": 712}
# (pages scored, pages in use)
SELECTIONS = {
    "short_tail": (64, 9),
    "middle": (4096, 3073),
    "high_ties": (8192, 8191),
    "verify_lookahead": (8256, 8193),
    "last_page": (16384, 16384),
}
# (rows, whether the output is packed for the next projection)
PREFILLS = {"bf16": (1537, False), "packed": (2048, True)}


def reference_pack(src, slots, request_ids, lengths, page_req, page_pos):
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


def reference_select(scores, live):
    """The 16 best live pages, the later page first on a tie, then -1."""
    valid = scores[..., :live]
    reversed_ids = valid.flip(-1).argsort(descending=True, stable=True)[..., :16]
    chosen = (live - 1 - reversed_ids).int()
    return torch.nn.functional.pad(chosen, (0, 16 - chosen.shape[-1]), value=-1)


def reference_unpack(packed):
    """Decode an MXFP8 sequence-parallel row."""
    codes = packed[:, :2048].view(torch.float8_e4m3fn).float().view(-1, 64, 32)
    scales = torch.exp2(packed[:, 2048:].float() - 127)
    return (codes * scales[..., None]).view(-1, 16, 128)


@pytest.mark.parametrize("lengths,bits", PACKS.values(), ids=PACKS)
def test_pack_matches_pytorch(lengths, bits):
    n = len(lengths)
    pages = [(length + 127) // 128 for length in lengths]
    count, width = sum(pages), max(lengths)
    gen = torch.Generator(device="cuda").manual_seed(127)
    src = torch.randint(
        256, (count, 18432), dtype=torch.uint8, device="cuda", generator=gen
    )
    # A nonzero row offset and padded table stride ensure the kernel can't
    # assume row-major physical request order or slot contiguity.
    table = torch.randint(
        -128 * count,
        128 * count,
        (n, width + 5),
        dtype=torch.int32 if bits == 32 else torch.int64,
        device="cuda",
        generator=gen,
    )[:, 1 : 1 + width]

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    args = (
        src,
        table,
        torch.arange(n - 1, -1, -1, dtype=torch.int64, device="cuda"),
        ints(lengths),
        ints([r for r, p in enumerate(pages) for _ in range(p * 2)]),
        ints([i for p in pages for i in range(p * 2)]),
    )
    out = torch.empty((count, 2, 128, 72), dtype=torch.uint8, device="cuda")
    pack_nvfp4_prefill(*args, out=out)
    assert torch.equal(out, reference_pack(*args))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pack_nvfp4_prefill(*args, out=out)
    # Replay must follow the current slot mapping, even for partial pages.
    table.add_(1)
    out.fill_(255)
    graph.replay()
    assert torch.equal(out, reference_pack(*args))


class _Cache:
    """One layer's keys or values, as SGLang's NVFP4 cache exposes them."""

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


def _decode_inputs(rows):
    """Zero queries and keys over 16 full pages, all of them selected."""
    slab = torch.zeros((16, 18432), dtype=torch.uint8, device="cuda")
    k, v = _Cache(slab[:, :9216]), _Cache(slab[:, 9216:])
    k.scales.fill_(0x38)
    v.scales.fill_(0x38)
    queries = torch.zeros((rows, 16, 128), dtype=torch.bfloat16, device="cuda")
    selected = torch.arange(16, dtype=torch.int32, device="cuda").repeat(1, rows, 1)
    lengths = torch.full((rows,), 2048, dtype=torch.int32, device="cuda")
    slots = torch.zeros_like(lengths)
    table = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0)
    return [queries, k, v, table, lengths, slots, 128, selected, 128**-0.5, 1.0]


@pytest.mark.parametrize("rows", DECODE_ROWS.values(), ids=DECODE_ROWS)
def test_decode_averages_unit_values(rows):
    args = _decode_inputs(rows)
    q, k, v = args[:3]
    plan = SparseDecodePlan(rows)
    assert plan.can_use_sparse_decode(q, k, v, args[7], 128)
    assert plan.is_contiguous_slab(k, v)
    # E2M1 +1, then -1 through the same scratch. With zero queries the exact
    # output is the mean of all the values, regardless of the page order.
    for value, code in ((1, 0x22), (-1, 0xAA)):
        v.payload.fill_(code)
        out = plan(*args)
        assert torch.equal(out, torch.full_like(q, value))
        if plan.scratch is not None:
            assert torch.count_nonzero(plan.scratch[1]).item() == 0


@pytest.mark.parametrize("width,live", SELECTIONS.values(), ids=SELECTIONS)
def test_decode_selects_the_best_live_pages(width, live):
    scores = torch.zeros((1, 8, width), device="cuda")
    scores[0, 1] = torch.arange(width, device="cuda", dtype=torch.float32)
    scores[0, 2] = scores[0, 1].remainder(7)
    scores[..., live:] = 1.0e6

    # Map every logical page into the 16-page fixture, even for a 2M context.
    args = _decode_inputs(8)
    table, lengths, selected = args[3], args[4], args[7]
    args[3] = table.repeat(1, width // 16)
    lengths.copy_(torch.arange(128 * live - 7, 128 * live + 1, device="cuda"))
    selected.fill_(-2)
    SparseDecodePlan(8)(*args, index_score=scores, final_lengths=lengths[-1:])
    expected = reference_select(scores, live)
    assert torch.equal(selected, expected)

    # A layout declined by the fused decoder must pick exactly the same pages.
    selected.fill_(-2)
    select_top16(scores, selected, (lengths + 127) // 128)
    assert torch.equal(selected, expected)


@pytest.mark.parametrize("rows,packed", PREFILLS.values(), ids=PREFILLS)
def test_prefill_averages_unit_values(rows, packed):
    q = torch.zeros((rows, 16, 128), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2, 2, 128, 72), dtype=torch.uint8, device="cuda")
    # Physical page 0 is a decoy. Page 1 has zero K, unit V (E2M1 0x2,
    # E4M3 0x38), so every causal row reads a convex combination of ones.
    side = kv[1].view(2, -1)
    side[:, 8192:] = 0x38
    side[1, :8192] = 0x22
    top = torch.full((1, rows, 16), -1, dtype=torch.int32, device="cuda")
    top[..., 0] = 0
    table = torch.ones((1, 1), dtype=torch.int32, device="cuda")
    ids = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(rows, device="cuda", dtype=torch.int32) % 128
    out = torch.full_like(q, float("nan"))
    dst = None
    if packed:
        dst = torch.zeros((rows, 2112), dtype=torch.uint8, device="cuda")
    nvfp4_sparse_prefill(
        q, kv, top, table, ids, positions, 1, 128**-0.5, out, pack_out=dst
    )
    if packed:
        assert torch.isnan(out).all()
        out = reference_unpack(dst)
    assert torch.equal(out.float(), torch.ones_like(out, dtype=torch.float32))
