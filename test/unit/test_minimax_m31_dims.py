"""The MiniMax-M3.1 FFN launch's per-TP widths on CPU: a TP4 build keys, names and
lays out as before the widths were a parameter, and a TP8 rank computes its 384 routed
columns of SGLang's 512-wide (or K3_OPT's 384-wide) experts without reading a padding
row, in no more LDS than TP4."""

import pytest

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.plan import key_tuple
from sgl_amd_mono.minimax_m31 import ffn
from sgl_amd_mono.minimax_m31 import spec as m31

TP8_PADDED = ffn.rank_dims(8, 512)  # SGLang's default: 384 padded to 512 for AITER
TP8_K3OPT = ffn.rank_dims(8, 384)  # SGLANG_AITER_K3_OPT=1: unpadded
LDS_LIMIT = 160 * 1024  # gfx950's LDS a workgroup


def _builds():
    for s in (1, 8, 9, 16):
        yield ffn.FfnBuild(tokens=s, tp=4)
        yield ffn.FfnBuild(tokens=s, tp=4, timeline=True)
        yield ffn.FfnBuild(tokens=s, tp=4, fault_site=1, fault_after=0)


@pytest.mark.parametrize(
    "dims", [ffn.TP4_DIMS, ffn.rank_dims(4), ffn.rank_dims(4, 768)]
)
def test_tp4_keys_and_names_as_before(dims):
    """Every TP4 spelling is TP4's widths, which add nothing to the key (main's:
    ``key_tuple(key, SOURCES)``) or to the kernel name."""
    assert dims == ffn.TP4_DIMS
    for key in _builds():
        assert ffn.key_params(key, dims) is key
        assert ffn.kernel_name(key, dims) == ffn.kernel_name(key)
    assert (
        ffn.kernel_name(ffn.FfnBuild(tokens=16, tp=4)) == "minimax_m3_mono_ffn_s16_tp4"
    )


def test_tp8_widths_key_and_name_apart():
    key = ffn.FfnBuild(tokens=16, tp=8)
    names = {ffn.kernel_name(key, d) for d in (ffn.TP4_DIMS, TP8_PADDED, TP8_K3OPT)}
    assert names == {
        "minimax_m3_mono_ffn_s16_tp8",
        "minimax_m3_mono_ffn_s16_tp8_i384s512k1024",
        "minimax_m3_mono_ffn_s16_tp8_i384s384k1024",
    }
    keyed = dict(key_tuple(ffn.key_params(key, TP8_PADDED), ffn.SOURCES))
    assert keyed["build.tokens"] == 16 and keyed["build.tp"] == 8
    assert (keyed["dims.inter"], keyed["dims.inter_stored"], keyed["dims.attn_k"]) == (
        384,
        512,
        1024,
    )
    k3opt = dict(key_tuple(ffn.key_params(key, TP8_K3OPT), ffn.SOURCES))
    assert k3opt["dims.inter_stored"] == 384 and k3opt != keyed


# main's TP4 scratch and LDS pool (sgl-amd-mono 48b650e, computed on CPU)
MAIN_SCRATCH = {1: 204544, 8: 1283584, 9: 1437952, 16: 2516992}
MAIN_POOL = {1: 6928, 8: 24608, 9: 17460, 16: 31040}
MAIN_MID = {1: (57088, 122880), 16: (894976, 1597440)}


@pytest.mark.parametrize("dims", [ffn.TP4_DIMS, ffn.rank_dims(4)])
def test_tp4_scratch_and_pool_as_before(dims):
    for s, nbytes in MAIN_SCRATCH.items():
        assert ffn.scratch_bytes(s, dims) == nbytes
        assert ffn.pool_words(s, dims) == MAIN_POOL[s]
    for s, region in MAIN_MID.items():
        assert ffn.scratch_layout(s, dims)["mid"] == region


def test_tp8_rank_widths():
    for d in (TP8_PADDED, TP8_K3OPT):
        assert (d.inter, d.attn_k, d.up_tiles, d.k2_steps, d.xmid_row) == (
            384,
            1024,
            24,
            3,
            196,
        )
        assert d.routed0 == ffn.SHARED0 + 24
    assert (TP8_PADDED.stored_tiles, TP8_K3OPT.stored_tiles) == (32, 24)
    assert ffn.rank_dims(8) == TP8_K3OPT


@pytest.mark.parametrize(
    "args",
    [(384, 384, 1000), (384, 256, 1024), (320, 512, 1024), (384, 400, 1024)],
    ids=["o_proj K", "stored under computed", "partial step", "stored partial step"],
)
def test_widths_the_launch_cannot_build_are_refused(args):
    with pytest.raises(AssertionError):
        ffn.Dims(*args)


@pytest.mark.parametrize(
    "dims", [ffn.TP4_DIMS, TP8_PADDED, TP8_K3OPT], ids=["tp4", "tp8", "tp8 k3opt"]
)
def test_routed_tiles_read_every_real_row_and_no_padding(dims):
    """Each expert's gate / up tiles cover its rank's ``inter`` rows of each w13 half
    exactly once; SGLang's padding rows (``inter .. inter_stored`` of each half) are
    never read."""
    for e in (0, 1, 127):
        base = e * 2 * dims.inter_stored
        gate = {base + r for r in range(dims.inter)}
        up = {base + dims.inter_stored + r for r in range(dims.inter)}
        read = []
        for j in range(dims.up_tiles):
            for rg in ffn.routed_rows(dims, e, j):
                read += range(rg * 16, rg * 16 + 16)
        assert len(read) == len(set(read)) and set(read) == gate | up


def test_tp4_routed_rows_as_before():
    for e, j in ((0, 0), (5, 47), (127, 13)):
        assert ffn.routed_rows(ffn.TP4_DIMS, e, j) == [e * 96 + j, e * 96 + 48 + j]


@pytest.mark.parametrize(
    "s, k, split",
    [(1, 2048, (8, 4)), (8, 2048, (8, 4)), (9, 2048, (4, 8)), (16, 2048, (4, 8))]
    + [(1, 1024, (8, 2)), (8, 1024, (8, 2)), (9, 1024, (4, 4)), (16, 1024, (4, 4))],
)
def test_oproj_split_covers_k(s, k, split):
    assert ffn.oproj_split(s, k) == split
    waves, steps = split
    assert waves * steps * 64 == k and steps % 2 == 0  # whole 16x16x128 MFMAs
    assert ffn.oproj_split(s) == ffn.oproj_split(s, ffn.ATTN_K)


def _lds_bytes(s, dims):
    """``build_ffn``'s LDS struct: red, tab, contrib, pool (16-byte aligned words)."""
    return 4 * (
        ffn.WAVES * 2 * 64 * 4 + ffn.T_WORDS + 2 * 80 * 16 + ffn.pool_words(s, dims)
    )


# the compiled kernels' .group_segment_fixed_size (FlyDSL COMPILE_ONLY, gfx950)
COMPILED_LDS = {
    (ffn.TP4_DIMS, 1): 66816,
    (ffn.TP4_DIMS, 8): 137536,
    (ffn.TP4_DIMS, 9): 108944,
    (ffn.TP4_DIMS, 16): 163264,
    (TP8_PADDED, 9): 74384,
    (TP8_PADDED, 16): 101824,
    (TP8_K3OPT, 16): 101824,
}


def test_tp8_fits_where_tp4_does():
    for (dims, s), nbytes in COMPILED_LDS.items():
        assert _lds_bytes(s, dims) == nbytes, (dims, s)
    for s in range(1, ffn.MAX_TOKENS + 1):
        tp4 = _lds_bytes(s, ffn.TP4_DIMS)
        assert _lds_bytes(s, TP8_PADDED) == _lds_bytes(s, TP8_K3OPT) <= tp4 <= LDS_LIMIT
        assert ffn.scratch_bytes(s, TP8_PADDED) <= ffn.scratch_bytes(s, ffn.TP4_DIMS)


@pytest.mark.parametrize("tp, nbytes", [(4, 5243136), (8, 10486016)])
def test_peer_regions_fill_each_parity_half_at_tp(tp, nbytes):
    """The last rank's last MoE pair ends each parity half exactly, and the guard has
    a flag word for every rank."""
    c = {"tp": tp}
    attn_end = (ffn.attn_pair(c, tp - 1, ffn.MAX_TOKENS - 1, ffn.TRIPLES - 1) + 1) * 8
    ffn_end = (ffn.ffn_pair(c, tp - 1, ffn.MAX_TOKENS - 1, ffn.HIDDEN // 2 - 1) + 1) * 8
    assert attn_end == ffn.ffn_pair(c, 0, 0, 0) * 8
    assert ffn_end == ffn.peer_half_bytes(tp)
    assert (
        ffn.peer_bytes(tp) == nbytes == 2 * ffn.peer_half_bytes(tp) + guard.FLAG_BYTES
    )
    assert tp <= guard.FLAG_WORDS


@pytest.mark.parametrize("k, cols", [(384, 16), (512, 16), (768, 24), (6144, 192)])
def test_scale_columns_as_e8m0_shuffle_pads_them(k, cols):
    """K / 32 group-32 scales padded to 8 columns (12 -> 16 at K3_OPT's 384); the
    launch's scale reads (``a16w4.scale_loads``) take ``ceil(K / 256)`` 8-column
    groups a 32-row block."""
    assert m31._scale_cols(k) == cols == -(-k // 256) * 8
