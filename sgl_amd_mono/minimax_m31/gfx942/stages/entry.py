# SPDX-License-Identifier: Apache-2.0
"""The entry of a step on gfx942: the tokens' embeddings from this rank's shard of
the vocabulary.

SGLang's ``VocabParallelEmbedding`` under TP: every rank holds the rows of its
window of the vocabulary (and of its window of the added vocabulary), embeds the
tokens of its windows and leaves zeros for the others (``_vocab_parallel_embedding_
kernel``), and the ranks' rows are summed (the all-reduce the layer launch's seam
does: ``stages.seam``). ``embed_cols`` is the first half, a copy: the weight row's
bits for a token of the shard, zero bits for any other int64.

A task is 32 columns of every row, the seam's task: thread ``(row, pair)`` = ``(tid
/ 16, tid % 16)`` holds the row's bf16 pair ``16 task + pair``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common import arch
from sgl_amd_mono.common.arch import BLOCKS
from sgl_amd_mono.common.ops import rsrc
from sgl_amd_mono.common.plan import THREADS, kernel_sources, key_tuple

from ..fp8 import bounded, held, masked_load

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

HIDDEN = 6144
COLS = 32  # columns of a task: a row's 16 bf16 pairs are one 16-lane group
EMBED_TASKS = HIDDEN // COLS
MAX_ROWS = THREADS // (COLS // 2)


class Shard(msgspec.Struct, frozen=True):
    """A rank's shard of the vocabulary, ``VocabParallelEmbedding.shard_indices``:
    the tokens ``org_start .. org_end - 1`` are the weight's rows from 0, the added
    tokens ``added_start .. added_end - 1`` its rows past those and ``org_padding``
    padding rows. ``vocab``: the weight's rows."""

    vocab: int
    org_start: int
    org_end: int
    org_padding: int = 0
    added_start: int = 0
    added_end: int = 0

    def __post_init__(self):
        # every bound below 2^31: the kernel compares a token's low dword
        bounds = (self.org_start, self.org_end, self.added_start, self.added_end)
        assert all(0 <= b < 1 << 31 for b in bounds), bounds
        assert self.org_start <= self.org_end and self.added_start <= self.added_end
        last = self.org_end - self.org_start
        if self.added_end > self.added_start:
            last += self.org_padding + self.added_end - self.added_start
        assert 0 <= last <= self.vocab, (last, self.vocab)
        # a row's dwords are addressed in 32 bits
        assert self.vocab * HIDDEN * 2 < 1 << 31, self.vocab

    @property
    def added_offset(self) -> int:
        """What an added token's index is past its row of the weight."""
        return self.added_start - (self.org_end - self.org_start) - self.org_padding


@flyc.jit
def embed_cols(tid, rows, ids, table, sh, task, emit):
    """Columns ``32 task ..`` of the embeddings of ``rows`` tokens (``rows <=
    MAX_ROWS``), on one workgroup (every thread calls it).

    ``ids``: the address of the tokens, int64 ``[rows]``. ``table``: the address of
    this rank's weight, bf16 ``[sh.vocab, HIDDEN]`` (``sh``: its ``Shard``).
    ``emit(row, pair, word)``: called under the mask of the threads that hold a row,
    ``word`` = the bf16 pair ``pair`` of token row ``row``: the weight's, or zero for
    a token of no window of the shard."""
    half = COLS // 2
    t, cp = tid // half, task * half + tid % half
    live = t < rows
    tok = fx.Vector(
        masked_load(bounded(ids, 8 * rows), 2 * t, vec_width=2, dtype=T.i32, mask=live)
    )
    lo, hi = fx.Int32(tok[0]), fx.Int32(tok[1])
    # a token the windows can hold: an int64 in 0 .. 2^31 - 1
    small = (hi == 0) & (lo >= 0)
    in_org = small & (lo >= sh.org_start) & (lo < sh.org_end)
    in_added = small & (lo >= sh.added_start) & (lo < sh.added_end)
    valid = live & (in_org | in_added)
    local = fx.Int32(in_org.select(lo - sh.org_start, lo - sh.added_offset))
    local = fx.Int32(valid.select(local, fx.Int32(0)))
    word = fx.Int32(
        masked_load(
            bounded(table, sh.vocab * HIDDEN * 2),
            local * (HIDDEN // 2) + cp,
            vec_width=1,
            dtype=T.i32,
            mask=valid,
        )
    )
    if live:
        emit(t, cp, word)


# ---------------------------------------------------------------- a launch of its own
class EmbedBuild(msgspec.Struct, frozen=True):
    """One rank's embeddings of ``rows`` tokens as a launch of its own (the kernel
    tests): int64 ``[rows]`` -> bf16 ``[rows, HIDDEN]``, before the ranks' sum."""

    rows: int
    vocab: int
    org_start: int
    org_end: int
    org_padding: int = 0
    added_start: int = 0
    added_end: int = 0
    blocks: int = BLOCKS

    @property
    def shard(self) -> Shard:
        return Shard(
            vocab=self.vocab,
            org_start=self.org_start,
            org_end=self.org_end,
            org_padding=self.org_padding,
            added_start=self.added_start,
            added_end=self.added_end,
        )


EMBED_ARGS = ("ids", "table", "out")


def embed_bytes(key: EmbedBuild) -> dict[str, int]:
    """The bytes ``build_embed``'s launch reads or writes of each of its tensors. (A
    token names a row of the table; ``embed_cols`` reads zeros for one outside the
    rank's shard, with no access.)"""
    return {
        "ids": key.rows * 8,
        "table": key.vocab * HIDDEN * 2,
        "out": key.rows * HIDDEN * 2,
    }


def embed_args(key: EmbedBuild, t) -> tuple:
    """``build_embed``'s launch arguments but the stream, from the host's tensors (by
    the names of ``EMBED_ARGS``), each held to ``embed_bytes``."""
    held(embed_name(key), embed_bytes(key), t)
    return tuple(t[n].data_ptr() for n in EMBED_ARGS)


def embed_name(key: EmbedBuild) -> str:
    return (
        f"minimax_m31_gfx942_embed_s{key.rows}_v{key.vocab}_o{key.org_start}_"
        f"{key.org_end}_p{key.org_padding}_a{key.added_start}_{key.added_end}"
        f"_g{key.blocks}"
    )


def _row_store(out):
    r_out = rsrc(out)

    def emit(row, pair, word):
        bo.buffer_store(word, r_out, row * (HIDDEN // 2) + pair)

    return emit


@flyc.jit
def _run_embed(tid, bid, key, sh, ids, table, out):
    emit = _row_store(out)
    for task in range(bid, EMBED_TASKS, key.blocks):
        embed_cols(tid, key.rows, ids, table, sh, task, emit)


def build_embed(key: EmbedBuild):
    """``launch(ids, table, out, stream)``: addresses of the int64 ``[rows]`` tokens,
    this rank's bf16 ``[vocab, HIDDEN]`` weight and the bf16 ``[rows, HIDDEN]``
    output. Task ``t`` (32 columns) runs on workgroup ``t % blocks``."""
    assert arch.GFX942, arch.ARCH
    assert 1 <= key.rows <= MAX_ROWS, key.rows
    sh = key.shard
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=embed_name(key), known_block_size=[THREADS, 1, 1])
    def kembed(ids: Int64, table: Int64, out: Int64):
        _ = keyed
        _run_embed(fx.thread_idx.x, fx.block_idx.x, key, sh, ids, table, out)

    @flyc.jit
    def launch(ids: Int64, table: Int64, out: Int64, stream: fx.Stream = _STREAM):
        _ = keyed
        kembed(ids, table, out).launch(
            grid=(key.blocks,), block=(THREADS,), stream=stream
        )

    return launch
