# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1 and K2 attention geometry and scratch layout."""

import msgspec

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
# A tuned build (``layer.MonoBuild.tuned``) publishes the flags many CTAs poll (XRDY,
# QRDY, CRDY, ARDY) into COPIES copies on lines of their own, and CTA b polls copy
# b % COPIES: 256 CTAs spinning on one region's lines serialize (vLLM #63027).
COPIES = 8


def flag_stride(n: int) -> int:
    """Pairs a copy of an n-flag region: whole 128 B lines."""
    return -(-n // 16) * 16


def flag_copy(c, bid, stride):
    """The first pair of the flag copy CTA ``bid`` polls (generic: 0)."""
    return bid % COPIES * stride if c.get("tuned", False) else 0


def on_copy(copy, i):
    """Flag ``i`` of the copy at pair ``copy`` (``flag_copy``)."""
    return i if isinstance(copy, int) and copy == 0 else copy + i


def flag_pairs(n: int, tuned: bool) -> int:
    """An n-flag region's pairs: a tuned build's ``COPIES`` copies."""
    return COPIES * flag_stride(n) if tuned else n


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
    """Whether K1 runs each wqkv row tile's chains on two CTAs: SGLang's order of an even
    chain count, and room past their 224 of 256 CTAs for the norms, gates, qkv and key table."""
    waves, halves, _ = wqkv_order(s)
    return not halves and waves % 2 == 0 and 2 * WQKV_TASKS + 4 * own < 256


def token_tiles(s):
    return [(t0, min(TILE, s - t0)) for t0 in range(0, s, TILE)]


def tile_rows(s):
    return min(s, TILE)


def byte_layout(items, start=0, align=256):
    out, off = {}, start
    for name, nbytes in items:
        off = round_up(off, align)
        out[name] = (off, nbytes)
        off += nbytes
    return out


def front_scratch(s: int, d: Dims, tuned: bool = False) -> dict:
    """Return K1's scratch regions -> (byte offset, bytes) (``tuned``: the polled flags'
    copies)."""
    return byte_layout(
        [
            ("x8", s * HIDDEN),  # e4m3 words (S > 16: quantized once, shared)
            ("x8s", s * HIDDEN // 32 * 4),  # an i32 code a group
            # a flag a (token, K half)
            ("xrdy", flag_pairs(WQKV_KPARTS * s, tuned) * PAIR),
            ("qkvp", WQKV_KPARTS * s * QKV_ROWS * PAIR),
            ("qx8", s * Q_RANK),  # e4m3 words
            ("qx8s", s * Q_RANK // 32 * 4),  # an i32 code a group
            ("qrdy", flag_pairs(s, tuned) * PAIR),
            # an index source's ``index_query``: bf16 IQ, a flag a (token tile, 16-column task)
            ("iq", s * 4096 * 2),
            ("iqrdy", cdiv(s, 16) * 256 * PAIR),
        ]
    )


def front_copies(s: int) -> dict:
    """A TP4 target K1's XRDY / QRDY flag copies (``front.FrontBuild.copies``): regions
    of their own past every other one, so no region moves."""
    return byte_layout(
        [
            ("xrdy_c", flag_pairs(WQKV_KPARTS * s, True) * PAIR),
            ("qrdy_c", flag_pairs(s, True) * PAIR),
        ]
    )


def back_copies(s: int, d: Dims) -> dict:
    """A TP4 target K2's CRDY / ARDY flag copies (``back.BackBuild.copies``): regions
    of their own past every other one, so no region moves."""
    return byte_layout(
        [
            ("crdy_c", flag_pairs(s * d.heads // 8, True) * PAIR),
            ("ardy_c", flag_pairs(d.woa_tasks * cdiv(s, ROWS), True) * PAIR),
        ]
    )


def back_scratch(s: int, d: Dims, start: int = 0, tuned: bool = False) -> dict:
    """Return K2's scratch regions past ``start`` -> (byte offset, bytes) (``tuned``: the
    polled flags' copies)."""
    # must match back.chunk_keys
    ck = 64 if d.head_tiles == 2 and s * cdiv(KEYS, 64) <= 256 else 128
    nchunk = cdiv(KEYS, ck)
    return byte_layout(
        [
            ("part", s * nchunk * d.heads * HEAD_DIM * 2),  # bf16 partials
            ("pstat", s * nchunk * d.heads * 8),  # (max, sum) f32
            ("srdy", s * nchunk * PAIR),
            ("xo", s * d.q_rows * 2),  # bf16: wo_a reads it unquantized
            ("crdy", flag_pairs(s * d.heads // 8, tuned) * PAIR),
            ("x8b", s * d.o_rows),
            ("x8bs", s * d.o_rows // 32 * 4),
            # a flag a wo_a unit
            ("ardy", flag_pairs(d.woa_tasks * cdiv(s, ROWS), tuned) * PAIR),
        ],
        start=start,
    )
