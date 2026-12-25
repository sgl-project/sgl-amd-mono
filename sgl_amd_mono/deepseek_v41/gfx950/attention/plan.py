# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1 and K2 attention geometry and scratch layout."""

import msgspec

from sgl_amd_mono.common.plan import BLOCKS, WAVES

HIDDEN = 5120
Q_RANK = 1280
KV_DIM = 512
QKV_ROWS = Q_RANK + KV_DIM  # 1792
HEAD_DIM = 512
NOPE = 448
ROPE = 64
HALF = ROPE // 2
N_HEADS = 64
O_GROUPS = 8
O_RANK = 1024
WINDOW = 128
TOPK = 512
EPS = 1e-20

ROWS = 16  # GEMV rows a task
TILE = 16  # tokens a GEMV pass (an MFMA's N)
HEAD_TILE = 16  # heads an attention MFMA takes
WOA_ROWS = 32  # a wo_a task's rows: one MX group of its output

# KV record (V4 fp8_ds_mla): 576 B rows (448 e4m3, 64 bf16), then 8 B of scales a token
DATA = 576

PAIR = 8  # a mailbox (value, tag) pair
KEYS = TOPK + WINDOW  # a token's attention keys at most

# A polled flag region is published in COPIES copies, 128 B apart, and CTA b polls
# copy b % COPIES: 256 CTAs spinning on one line serialize on the producer's store.
COPIES = 8


def flag_stride(n: int) -> int:
    """Pairs a copy of an ``n``-flag region: whole 128 B lines."""
    return -(-n // 16) * 16


def flag_copy(bid, stride):
    """The first pair of the flag copy CTA ``bid`` polls."""
    return (bid % COPIES) * stride


def cdiv(a, b):
    return -(-a // b)


def round_up(a, b):
    return cdiv(a, b) * b


class Dims(msgspec.Struct, frozen=True):
    tp: int

    def __post_init__(self):
        assert self.tp in (2, 4), self.tp

    @property
    def heads(self) -> int:
        return N_HEADS // self.tp

    @property
    def head_tiles(self) -> int:
        return self.heads // HEAD_TILE

    @property
    def groups(self) -> int:
        return O_GROUPS // self.tp

    @property
    def group_k(self) -> int:
        """wo_a's K a group: its eight heads' outputs."""
        return self.heads // self.groups * HEAD_DIM  # 4096

    @property
    def o_rows(self) -> int:
        return self.groups * O_RANK

    @property
    def q_rows(self) -> int:
        return self.heads * HEAD_DIM

    @property
    def wqb_tasks(self) -> int:
        return self.q_rows // ROWS

    @property
    def woa_tasks(self) -> int:
        return self.o_rows // WOA_ROWS

    @property
    def wob_tasks(self) -> int:
        return HIDDEN // ROWS  # 320


WQKV_TASKS = QKV_ROWS // ROWS  # 112
WQKV_KPARTS = 2  # X8's K halves (a flag each); an LDS window of the wqkv GEMV


def wqkv_order(s):
    """Return SGLang's wqkv_a K order at width s as (chains, halves, sum order)."""
    if s <= 32:
        w = 16 if s <= 4 else 8
        return w, False, tuple(range(w))
    assert s <= 64
    return 5, True, (0, 4, 1, 2, 3)


def wqkv_split(s, own):
    """Whether K1 runs each wqkv row tile's chains on two CTAs (measured off).

    A split row tile (2 CTAs of 40 KB weights, K half each) measured a *slower* wqkv phase
    than one CTA of 80 KB (s100w: profile K1 marks 34 -> 36 h1 4.1 vs 2.8 us, h5 4.2 vs
    2.6 us; the 224 CTAs issuing their wq_b / index-query weights after the GEMV leave
    the qrdy poll waiting behind them; h5/h6 K1 26.4/26.8 -> 20.6/20.2 us without the
    split, h1 ties at 16.1 us)."""
    return False


def token_tiles(s):
    """Balanced token tiles: the fewest tiles of at most ``TILE`` tokens, split evenly.

    24 tokens is 2 x 12, not 16 + 8: every tile's CTAs read the same weight bytes, so
    an even split trims the critical group's X8 / XO rows, its GEMV epilogue and its
    stores.  ``len(token_tiles(s))`` is unchanged (the grid placement keys on it)."""
    nt = cdiv(s, TILE)
    base, rem = divmod(s, nt)
    return [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nt)]


def woa_units(s: int, d: "Dims") -> int:
    """wo_a's units: a (task, tile) each once there is more than one token tile and
    they fit the CTAs, else a task each (see back.woa_units)."""
    nt = len(token_tiles(s))
    return d.woa_tasks * nt if nt > 1 and d.woa_tasks * nt <= BLOCKS else d.woa_tasks


def comb_heads(d: "Dims", s: int) -> int:
    """Heads a combine unit merges: 2 when the 2-head units and the wo_a units fit the
    grid without overlap (each unit reads half a 4-head unit's chunk partials, at twice
    as many CTAs reading them: the combine tail that gates wo_a's crdy publish halves),
    else 4 when the 4-head units fit, else 8 (all eight waves of a CTA a unit)."""
    if s * (d.heads // 2) + woa_units(s, d) <= BLOCKS:
        return 2
    return 4 if s * (d.heads // 4) + woa_units(s, d) <= BLOCKS else WAVES


def split_geom(d: "Dims", s: int, ratio: int):
    """(chunk_keys, nchunk, ngrp) of a split build.

    A window-only build (ratio 0) sees at most 192 keys: two balanced 96-key
    chunks (six 16-key tiles) keep the two-chunk combine and drop the 64-key dead
    tail a 2 x 128 layout computes.  Compressed builds use 128-key chunks (a
    16-key tile a wave, eight waves a unit) unless 64-key chunks fit twice as many
    16-head units in the grid: a 64-key unit loads half the keys and computes half
    the QK/PV (its four key tiles on waves 0..3, all eight waves on the PV), so the
    split runs on twice the CTAs; the combine folds ``nchunk`` partials either way."""
    keys = 192 if ratio == 0 else KEYS  # a window-only layer sees at most 192 keys
    if ratio == 0:
        # 3 x 64-key chunks fit the grid at S=25 but measured 2.7% slower on h8
        # (combine 2 -> 3 chunks); 2 x 96 keeps 2 chunks and 25% fewer keys a unit.
        nchunk = cdiv(keys, 96)
        ngrp = 2 if d.head_tiles == 2 and 2 * s * nchunk <= BLOCKS else 1
        return 96, nchunk, ngrp
    n128 = cdiv(keys, 128)
    ck = 128
    nchunk = n128
    ngrp = 2 if d.head_tiles == 2 and 2 * s * n128 <= BLOCKS else 1
    n64 = cdiv(keys, 64)
    if d.head_tiles == 2 and 2 * s * n64 <= BLOCKS and n64 > nchunk:
        ck, nchunk, ngrp = 64, n64, 2
    return ck, nchunk, ngrp


def tile_rows(s):
    return min(s, TILE)


def byte_layout(items, start=0, align=256):
    out, off = {}, start
    for name, nbytes in items:
        off = round_up(off, align)
        out[name] = (off, nbytes)
        off += nbytes
    return out


def front_scratch(s: int, d: Dims) -> dict:
    """Return K1's scratch regions -> (byte offset, bytes)."""
    return byte_layout(
        [
            ("x8", s * HIDDEN),  # e4m3 words (S > 16: quantized once, shared)
            ("x8s", s * HIDDEN // 32 * 4),  # an i32 code a group
            ("xrdy", WQKV_KPARTS * s * PAIR),  # a flag a (token, K half)
            ("qkvp", WQKV_KPARTS * s * QKV_ROWS * PAIR),
            ("qx8", s * Q_RANK),  # e4m3 words
            ("qx8s", s * Q_RANK // 32 * 4),  # an i32 code a group
            ("qrdy", s * 16 * PAIR),  # 16 pairs (128 B) a flag: one cache line each
            # an index source's ``index_query``: bf16 IQ, a flag a (token tile, 16-column task)
            ("iq", s * 4096 * 2),
            ("iqrdy", cdiv(s, 16) * 256 * PAIR),
            # the head weights' K splits: [tile][head tile][split][16 rows][16 heads] f32
            # and a flag a split
            ("iwp", cdiv(s, 16) * 2 * 10 * 16 * 16 * 4),
            ("iwrdy", cdiv(s, 16) * 2 * 10 * PAIR),
        ]
    )


def back_scratch(s: int, d: Dims, start: int = 0) -> dict:
    """Return K2's scratch regions past ``start`` -> (byte offset, bytes)."""
    # must match back.split_geom: the largest over the compressed and window-only builds
    geoms = [split_geom(d, s, r) for r in (0, 1)]
    nchunk = max(g[1] for g in geoms)
    nflags = max(g[1] * g[2] for g in geoms)
    return byte_layout(
        [
            ("part", s * nchunk * d.heads * HEAD_DIM * 2),  # bf16 partials
            ("pstat", s * nchunk * d.heads * 8),  # (max, sum) f32
            ("srdy", COPIES * flag_stride(s * nflags) * PAIR),
            ("xo", s * d.q_rows * 2),  # bf16: wo_a reads it unquantized
            ("crdy", COPIES * flag_stride(s * (d.heads // comb_heads(d, s))) * PAIR),
            ("x8b", s * d.o_rows),
            ("x8bs", s * d.o_rows // 32 * 4),
            # a flag a wo_a unit, COPIES copies like srdy: wo_b's 256 CTAs poll all
            # woa_tasks flags, so one line per flag serialized them
            ("ardy", COPIES * flag_stride(d.woa_tasks * cdiv(s, ROWS)) * PAIR),
        ],
        start=start,
    )
