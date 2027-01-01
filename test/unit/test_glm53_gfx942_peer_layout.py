# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: a launch's peer buffer (``layout.layout``'s second dictionary)
keeps its regions apart. A region the ranks trade through has two slots, by the
launch's parity, a stride apart: the attention's and the FFN's reduces, the DCP
summaries, layer 0's input rows and the rows' top-k lists where the launch has them,
and the tail's logits; the guard's flags are ``FLAG_BYTES``. Whatever the sizes, every
slot and the flags lie inside the buffer's ``_bytes`` (what the runner allocates) and
no two share a byte, at every width the spec builds, at TP8."""

import pytest

from sgl_amd_mono.glm53.gfx942 import layout as L
from sgl_amd_mono.glm53.gfx942.admission import WIDTHS

# a region's stride, where it has two slots
STRIDES = {
    "attn": "_part_stride",
    "ffn": "_part_stride",
    "dcp": "_dcp_part_stride",
    "xin": "_xin_stride",
    "lists": "_lists_stride",
    "logits": "_logits_stride",
}
HEADS, TP, TOPK, MAX_SEQ = 8, 8, 2048, 1 << 20


def _layout(*args, **kwargs):
    # the layout reads the guard's flag bytes, and the guard imports FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    return L.layout(*args, **kwargs)


def _ranges(sy):
    """The buffer's byte ranges that hold something: each region's two slots, and the
    flags."""
    from sgl_amd_mono.common.guard import FLAG_BYTES

    ranges = [(sy["flags"], sy["flags"] + FLAG_BYTES)]
    for name, stride in STRIDES.items():
        if name in sy and sy[stride]:
            ranges += [
                (sy[name] + slot * sy[stride], sy[name] + (slot + 1) * sy[stride])
                for slot in range(2)
            ]
    return sorted(ranges)


def _held_apart(sy):
    ranges = _ranges(sy)
    assert ranges[0][0] >= 0 and max(end for _, end in ranges) <= sy["_bytes"]
    # in the order of their starts, each ends before the next begins
    for (_, end), (start, _) in zip(ranges, ranges[1:]):
        assert end <= start
    return len(ranges)


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("tokens", [False, True])
@pytest.mark.parametrize("indexer", [False, True])
@pytest.mark.parametrize("rows", WIDTHS)
def test_a_layers_peer_regions_share_no_byte(rows, indexer, tokens, dcp):
    _, sy = _layout(
        rows, HEADS, TP, TOPK, indexer, MAX_SEQ, dcp_size=dcp, tokens=tokens
    )
    # attn's and ffn's two slots and the flags, and the two slots of each of the
    # DCP summaries, layer 0's input rows and the top-k lists that the launch has
    has = [dcp > 1, tokens, "lists" in sy]
    assert ("xin" in sy) == tokens and bool(sy["_dcp_part_stride"]) == (dcp > 1)
    assert _held_apart(sy) == 5 + 2 * sum(has)


@pytest.mark.parametrize("rows", WIDTHS)
def test_the_tails_logits_and_its_flags_share_no_byte(rows):
    _, sy = _layout(rows, HEADS, TP, TOPK, head_vocab=1024)
    assert _held_apart(sy) == 3
