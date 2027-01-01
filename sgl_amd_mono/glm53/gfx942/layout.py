# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/layout.py

"""Compile-time storage layout and CTA schedule for the GLM-5 MonoKernel."""

from .config import (
    HIDDEN,
    INTER,
    KV_LORA,
    MOE_SLOTS,
    N_EXPERTS,
    NOPE_DIM,
    PE_DIM,
    Q_LORA,
    QKV_A_ROWS,
    TOP_K,
    V_DIM,
)
from .tiles import (
    BLOCKS,
    Q_B_TILE,
    QKV_A_TILE,
    ROUTER_TILE,
    ROW_TILE,
    UG_TILE,
    UK_TILE,
    UV_TILE,
    WAVES,
)

INDEX_HEADS = 32
INDEX_DIM = 128
# LM-head rows a tail task computes
HEAD_TILE = 16
# rows the input projection and the tail stage in LDS at a time (a sweep); a wider
# launch runs more sweeps. gfx950 stages 8 (96 KB of the arena at 8 rows); 4 rows
# are 48 KB, inside gfx942's 64 KB
SAMPLE_ROWS = 4
# the keys a split-attention task stages in LDS, at every width
SPARSE_KEYS_PER_TASK = 32
# launches of up to this many rows keep the arena they had before the 12- and 16-row
# widths (their new rows in the q or reduction region, no expert-slot region, a 3-bit
# row index), so a change for the wider launches cannot grow theirs. gfx942's LDS a
# workgroup is 64 KB at every width (``common.arch.LDS_BYTES``): the builder refuses a
# launch whose arena is larger. A wider launch's MoE stages half of each row's K in a
# CTA's LDS (two CTAs a pair of up/gate tiles, ``ugh``) and keeps down's products out
# of it (``dnp``)
COMPACT_ROWS = 8

INDEX_Q_ROWS = INDEX_HEADS * INDEX_DIM
INDEX_TILE = 16
INDEX_KEYS_PER_TASK = 64
# a row's top-k runs on up to this many slices (CTAs). gfx950 has 64, whose slices of
# a 1M-key row hold 16,384 radix keys (75 KB of LDS with the selection's lists);
# gfx942's 64 KB holds a slice of 8,192, so a row past 64 x 8,192 keys takes more
INDEX_SEL_SLICES = 128
# the radix keys of a slice that gfx942's LDS holds with the selection's lists (the
# next size, a chunk of threads x INDEX_SEL_ITEMS more, does not fit), and so the keys
# a row selects over at most: the longest context a launch that runs an indexer
# serves (``admission.context_reason``)
INDEX_SLICE_KEYS = 8192
INDEX_MAX_KEYS = INDEX_SEL_SLICES * INDEX_SLICE_KEYS
# the most slices a row takes before its slices fill (gfx950's INDEX_SEL_SLICES): a
# row of up to 64 x 8,192 keys is sliced as gfx950 slices it
INDEX_ROUND_SLICES = 64
# a selecting thread's keys a round of the paged top-k
INDEX_SEL_ITEMS = 8
# pages a scoring CTA of a launch below 4 rows copies into LDS at a time (gfx950: 8,
# 68 KB; from 4 rows the keys go to registers)
INDEX_SCORE_BATCH_PAGES = 4
# a scoring CTA's run of a request's index pages is at least this many, or all of them
INDEX_SCORE_PAGES = 2


def paged_select_lds(slice_keys: int, block_size: int) -> tuple:
    """The paged top-k selection's X-region words (a CTA selects one row's slice):
    the slice's ``slice_keys`` radix keys, its block ids, its bins and the digit
    found, the row's bins, then its keys above the threshold's prefix. Returns
    (SLICE_KEYS, SBINS, STOT, SALIST); the selection needs SALIST + topk words."""
    sbins = slice_keys + slice_keys // block_size + 2
    stot = sbins + 72
    return slice_keys, sbins, stot, stot + 64


INDEX_CAND_STAGE_CAP = 16384
# radix digits of the sliced top-k; a row has a slice per this many keys (rounded up),
# up to the slices that let every row of the launch select in one round of the grid,
# and past that the fewest slices that hold their keys, at most INDEX_SEL_SLICES
INDEX_SEL_DIGITS = 6
INDEX_SEL_SLICE_KEYS = 1024


def round_slices(rows: int) -> int:
    """The most slices a row of a ``rows``-row launch takes while every row's slices
    fit in one round of the grid."""
    return min(INDEX_ROUND_SLICES, BLOCKS // rows)


assert INDEX_SEL_SLICES == 2 * INDEX_ROUND_SLICES
assert INDEX_ROUND_SLICES & (INDEX_ROUND_SLICES - 1) == 0


def slice_run_shift(slices, minimum=min, maximum=max):
    """log2 of the tasks a row's slices take where the rows' slices do not interleave,
    for the most slices ``slices`` a row of the launch has: INDEX_ROUND_SLICES tasks,
    or INDEX_SEL_SLICES past that many slices, so whole rows fill a round of the
    grid. As ``select_slices``, on traced Int32 or on ints."""
    return (INDEX_ROUND_SLICES.bit_length() - 1) + minimum(
        maximum(slices - INDEX_ROUND_SLICES, 0), 1
    )


def slice_keys(
    index_max_seq: int, rows: int, block_size: int, threads: int, room: int, topk: int
) -> int:
    """The radix keys a selecting CTA of a ``rows``-row launch holds, in whole chunks
    of threads x INDEX_SEL_ITEMS: enough for every row of up to ``index_max_seq``
    keys to select in one round of the grid, as far as the selection (with its
    ``topk`` list) fits ``room`` X-region words and its counts 16 bits; at least a
    row's keys over INDEX_SEL_SLICES slices, for which the X region grows."""
    chunk = threads * INDEX_SEL_ITEMS
    least = -(-index_max_seq // INDEX_SEL_SLICES // chunk) * chunk
    keys = max(-(-index_max_seq // round_slices(rows) // chunk) * chunk, least)
    while keys > least and (
        keys >= 1 << 16 or paged_select_lds(keys, block_size)[3] + topk > room
    ):
        keys -= chunk
    assert keys < 1 << 16, "a slice's counts are 16 bits"
    return keys


def select_slices(bound, rows, keys, minimum=min, maximum=max):
    """(slices, keys a slice) of a row of ``bound`` keys in a ``rows``-row launch whose
    slices hold ``keys`` keys (``slice_keys``): runs of the row's keys in position
    order, none empty (one for an empty row). The kernel calls it on traced Int32 with
    ``fx.min`` and ``fx.max``, the CPU test on ints."""
    n = minimum(
        (bound + INDEX_SEL_SLICE_KEYS - 1) // INDEX_SEL_SLICE_KEYS, round_slices(rows)
    )
    n = maximum(n, (bound + keys - 1) // keys)
    n = maximum(minimum(n, INDEX_SEL_SLICES), 1)
    return n, (bound + n - 1) // n


def score_run_pages(run, pages, runs, minimum=min):
    """The first page of scoring run ``run`` of a request's ``pages`` index pages over
    ``runs`` runs, each with a page (``pages >= runs``): runs differ by at most a page
    and the longer ones come first, so the last runs, the ones of the CTAs that reach
    the scoring last, are the shorter. Run ``runs`` starts at ``pages``. As
    ``select_slices``, on traced Int32 or on ints."""
    short = pages // runs
    return run * short + minimum(run, pages - short * runs)


def score_run_of(page, pages, runs, minimum=min, maximum=max):
    """The run of ``score_run_pages`` that holds ``page``."""
    short = pages // runs
    longer = pages - short * runs
    return minimum(page // (short + 1), longer) + maximum(
        page - longer * (short + 1), 0
    ) // maximum(short, 1)


def slice_score_runs(rows: int, score_ctas: int, block_size: int) -> int:
    """The scoring runs the keys of one selecting slice touch at most in a
    ``rows``-row launch: a request's pages go to at most ``score_ctas`` runs, each
    but the last of INDEX_SCORE_PAGES pages or more (``score_run_pages`` when every
    CTA has a run). A row of fewer slices than its round of the grid has slices of at
    most INDEX_SEL_SLICE_KEYS keys. From there on a slice takes a
    ``round_slices``-th of the row or less; past the longer runs it spans only the
    shorter ones, a page shorter and of INDEX_SCORE_PAGES pages at the least. Either
    way its first and its last key may each fall inside a run."""
    short_row = (INDEX_SEL_SLICE_KEYS - 1) // block_size // INDEX_SCORE_PAGES
    full_round = (
        (INDEX_SCORE_PAGES + 1) * score_ctas // (INDEX_SCORE_PAGES * round_slices(rows))
    )
    return max(short_row, full_round) + 2


# The split of a launch's rows among the ranks for index scoring and the top-k: a
# row's keys are scored and its top-k selected on one rank (``index_row_rank``), which
# hands the row's list to the others. From this many rows; below it every rank keeps
# every row, since two rows on two ranks leave each rank a row's keys to read and one
# row would only wait for its list
INDEX_RANK_ROWS = 4
# The CTAs that push one row's list, each a part of its places: of the 2048, the 512
# a CTA's threads read in one round, a place a thread
INDEX_PUSH_PARTS = 4


def index_row_rank(row, npes: int):
    """The rank of ``npes`` that scores row ``row``. The rows go round the ranks, so a
    request's verify rows, which are consecutive and share the request's keys, fall to
    different ranks. On traced Int32 or on ints."""
    return row % npes


def index_row_place(row, npes: int):
    """Row ``row``'s place among the rows its rank scores (``index_row_rank``)."""
    return row // npes


def index_rank_rows(samples: int, npes: int) -> int:
    """The rows of a ``samples``-row launch one rank scores at the most: its share of
    them from INDEX_RANK_ROWS rows on, every row below it or without peers."""
    if npes == 1 or samples < INDEX_RANK_ROWS:
        return samples
    return -(-samples // npes)


DCP_SUMMARY_PAIRS = KV_LORA // 2 + 2


def split_acc_head(head_group, lane_group: int, element: int):
    """Map one split-PV MFMA row to its local attention head."""

    return head_group * WAVES + lane_group * 4 + element


def split_score_column(wave: int, lane: int):
    """Locate this wave's head column in a 16x16 MFMA score tile."""

    return wave + 16 * ((lane % 16) // 4)


def fp8_kv_upper_pair_lane(lane):
    return (lane & -4) + 2


def fp8_pe_upper_pair_lane(lane):
    return (lane & -2) + 1


N_QKV_A = QKV_A_ROWS // QKV_A_TILE
# the front splits each q_a / kv_a tile's K: the first FRONT_K_BIG on the tile's own CTA,
# the rest on one of the FRONT_SMALL_CTAS CTAs past them (two tiles' rests a CTA)
FRONT_K_BIG = 4096
FRONT_SMALL_CTAS = BLOCKS - N_QKV_A
N_ROW_TILES = HIDDEN // ROW_TILE
N_ROUTER = N_EXPERTS // ROUTER_TILE
XQ_BLOCKS = HIDDEN // 128
XQ_GROUPS = HIDDEN // 32
XQ_WAVES = (XQ_BLOCKS + N_ROUTER - 1) // N_ROUTER
assert XQ_WAVES * 4 <= WAVES


# AITER's (16, 16) layout of an FP8 weight [rows, K]: tiles of 16 rows x 32 K, a tile
# stored as its two halves of 16 K, each half row by row. Byte (row, k) is at
# ((row // 16) * (K // 32) + k // 32) * 512 + (k % 32 // 16) * 256 + (row % 16) * 16
# + k % 16. A K 32 block of a row group is 512 bytes
SHUFFLED_FP8_BLOCK_WORDS = 512 // 4


def shuffled_fp8_word(row_group, chunk, lane, k: int):
    """The dword of a weight in AITER's (16, 16) layout at which lane ``lane`` finds
    its 8 bytes of the first K 32 block of 64-K chunk ``chunk`` of row group
    ``row_group``: row ``lane % 16``, K 8 (lane // 16) .. + 8 of the block. The same K
    of the chunk's second block are ``SHUFFLED_FP8_BLOCK_WORDS`` dwords further. Plain
    arithmetic: it traces on a kernel's values and runs on ints."""
    b, r = lane // 16, lane % 16
    return (
        (row_group * (k // 32) + 2 * chunk) * 512
        + (b // 2) * 256
        + r * 16
        + (b % 2) * 8
    ) // 4


def dn_tile(samples: int, expert_mxfp4: bool = False) -> int:
    """Return rows per expert-down/FFN-reduce task for the tuned schedule."""

    return 32 if samples == 1 or (samples > 4 and expert_mxfp4) else HIDDEN // BLOCKS


def sparse_keys_per_task(samples: int, heads: int = WAVES) -> int:
    """The keys a split-attention task stages in LDS: 32, at every width
    and TP size. gfx950 narrows the tile from 64 keys only at TP2, where all 32 heads'
    queries are staged beside it; on gfx942 the 64-key tile alone (64 x 296 words,
    74 KB) is past the 64 KB of LDS, so every launch takes the 32-key tile whatever its
    rows and heads."""

    return SPARSE_KEYS_PER_TASK


def sparse_heads_per_task(samples: int, heads: int) -> int:
    """At wide TP2, share the cached keys across both halves of the MFMA tile."""
    return 2 * WAVES if samples > 4 and heads == 4 * WAVES else WAVES


def uv_tiles_per_task(samples: int, heads: int) -> int:
    """At wide TP2, merge a head's split results once for all its output tiles."""
    return V_DIM // UV_TILE if samples > 4 and heads == 4 * WAVES else 1


def sample_wave_batches(samples: int) -> int:
    return (samples + WAVES - 1) // WAVES


def ug_task_rounds(inter: int) -> int:
    return (inter + BLOCKS - 1) // BLOCKS


def down_prefetch_batch(samples: int, native_fp4_mfma: bool = False) -> int:
    if samples <= 4:
        return 9
    if native_fp4_mfma:
        return 4 if samples <= 6 else 3
    return 8


def down_x_words(
    samples: int, inter: int, expert_mxfp4: bool, native_fp4_mfma: bool = False
) -> int:
    return (
        samples * MOE_SLOTS * inter // (4 if native_fp4_mfma or not expert_mxfp4 else 2)
    )


def peer_two_shot(samples: int, tp: int) -> bool:
    """Whether a launch's TP reduces go through each tile's owner rank (tile % tp),
    whose region alone holds the tile's partials: one-shot's tp - 1 full pushes
    saturate XGMI only on long rows."""

    return tp > 1 and samples > (4 if tp > 4 else 8)


def dcp_summary_index(source, sample, tile, item, samples, n_uv):
    return ((source * samples + sample) * n_uv + tile) * DCP_SUMMARY_PAIRS + item


def dcp_uv_owner(tile, output_heads, rank):
    return tile // (V_DIM // UV_TILE) // output_heads == rank


def dcp_local_uv_tile(tile, output_heads):
    return tile % (output_heads * V_DIM // UV_TILE)


def ug_split(samples: int, inter: int = INTER):
    """Return the balanced up/gate leftover split for batches two and four."""

    full_tiles, remainder = divmod((samples * TOP_K + 1) * (inter // UG_TILE), BLOCKS)
    if samples not in (2, 4) or remainder == 0 or BLOCKS % remainder:
        return None
    segments = BLOCKS // remainder
    if (HIDDEN // 128) % segments or (HIDDEN // 128) // segments > WAVES // 2:
        return None
    return full_tiles, segments


def _align(size: int, alignment: int = 256) -> int:
    return (size + alignment - 1) // alignment * alignment


def layout(
    samples: int,
    heads: int,
    npes: int,
    sparse_attention_topk: int,
    with_indexer: bool = False,
    index_max_seq: int = 4096,
    inter: int = INTER,
    output_heads: int | None = None,
    dcp_size: int = 1,
    native_fp4_mfma: bool = False,
    tokens: bool = False,
    head_vocab: int = 0,
    act_fp4: bool = False,
):
    """Return byte offsets for per-rank scratch and symmetric peer buffers.

    ``act_fp4``: the experts' activations and mid as MXFP4 too, an E8M0 scale a
    32 values.

    ``tokens``: also the layer input's rows, which the token's owner rank pushes
    (``xin``, two slots by launch parity). ``head_vocab``: the tail launch's
    buffers instead, the gathered bf16 logits of a ``head_vocab`` vocabulary (two
    slots) and, from SAMPLE_ROWS + 1 to twice SAMPLE_ROWS rows, where a tile's two K
    halves run on two CTAs, the first half's sums of every (LM-head row of this
    rank, step row) (``hdq``).

    A launch that runs the indexer and splits its rows among the ranks
    (``index_rank_rows``) also has the rows' top-k lists as their ranks hand them
    over (``lists``, two slots by launch parity)."""
    from sgl_amd_mono.common.guard import FLAG_BYTES

    if head_vocab:
        part = samples * head_vocab * 4
        scratch = {"_bytes": 0}
        if SAMPLE_ROWS < samples <= 2 * SAMPLE_ROWS:
            scratch = {"hdq": 0, "_bytes": _align(head_vocab // npes * samples * 8)}
        return scratch, {
            "logits": 0,
            "_logits_stride": part,
            "flags": 2 * part,
            "_bytes": 2 * part + FLAG_BYTES,
        }
    split_count = sparse_attention_topk // sparse_keys_per_task(samples, heads)
    output_heads = heads if output_heads is None else output_heads
    pair_bytes = 8
    items = [
        ("q_a", samples * Q_LORA * pair_bytes),
        ("q_a2", samples * Q_LORA * pair_bytes),
        ("kv_a2", samples * (KV_LORA + PE_DIM) * pair_bytes),
        ("q_an", samples * Q_LORA // 2 * pair_bytes),
        ("kv_a", samples * (KV_LORA + PE_DIM) * pair_bytes),
        ("kvnew", samples * KV_LORA * pair_bytes),
        ("penew", samples * PE_DIM * pair_bytes),
        ("q_nope", samples * heads * NOPE_DIM * pair_bytes),
        ("q_pe", samples * heads * PE_DIM * pair_bytes),
        ("q_lat", samples * heads * KV_LORA * pair_bytes),
        ("sp_acc", samples * split_count * heads * KV_LORA * pair_bytes),
        ("sp_m", samples * split_count * heads * pair_bytes),
        ("sp_l", samples * split_count * heads * pair_bytes),
        ("o", samples * output_heads * V_DIM * pair_bytes),
        ("a", samples * HIDDEN * pair_bytes),
        ("scores", samples * N_EXPERTS * pair_bytes),
        ("xq", samples * HIDDEN // 4 * pair_bytes),
        (
            "xqs",
            samples
            * (XQ_GROUPS if native_fp4_mfma or act_fp4 else XQ_BLOCKS)
            * pair_bytes,
        ),
        ("sel", samples * MOE_SLOTS * pair_bytes),
        ("prob", samples * MOE_SLOTS * pair_bytes),
        ("mid", samples * MOE_SLOTS * inter * pair_bytes),
        # mid's FP8 blocks (four values a pair) and their scales; MXFP4: eight
        # values a pair, an E8M0 code a 32; MXFP8: an E8M0 a 32
        ("midq", samples * MOE_SLOTS * inter // 4 * pair_bytes),
        (
            "midqs",
            samples
            * MOE_SLOTS
            * inter
            // (32 if act_fp4 or native_fp4_mfma else 128)
            * pair_bytes,
        ),
        ("ugp", BLOCKS * samples * 2 * UG_TILE * pair_bytes),
        ("xqd", samples * HIDDEN * 4),
    ]
    if with_indexer:
        # the rows this rank scores and selects: the scores and the selection's
        # counts and candidates are kept for them alone
        rank_rows = index_rank_rows(samples, npes)
        items += [
            ("index_k", samples * INDEX_DIM * pair_bytes),
            # each row's new key as cached: its FP8 value words, then its scale
            ("index_k8", samples * (INDEX_DIM // 4 + 1) * pair_bytes),
            ("index_w", samples * INDEX_HEADS * pair_bytes),
            ("index_q", samples * INDEX_Q_ROWS // 2 * pair_bytes),
            ("index_qh", samples * INDEX_Q_ROWS // 2 * pair_bytes),
            ("index_scores", rank_rows * index_max_seq * pair_bytes),
            ("indices", samples * sparse_attention_topk * pair_bytes),
            # sliced top-k: per row, digit and slice the slice's 64 counts (two a
            # pair); per row the candidates (key, cache slot) under the threshold's prefix
            (
                "sel_hist",
                rank_rows * INDEX_SEL_DIGITS * INDEX_SEL_SLICES * 32 * pair_bytes,
            ),
            ("sel_cand", rank_rows * INDEX_CAND_STAGE_CAP * 2 * pair_bytes),
            # per row and scoring run, its two slice segments' first-digit counts (64
            # bins each, two a pair)
            ("score_hist", rank_rows * BLOCKS * 64 * pair_bytes),
        ]
    if samples > COMPACT_ROWS:
        items += [
            # up/gate above COMPACT_ROWS: per expert group and eight-intermediate
            # tile, each row's 16 sums (8 gate, 8 up) over the first half of K, which
            # the CTA of the second half adds its own to
            (
                "ugh",
                (samples * TOP_K + 1) * (inter // 8) * samples * 16 * pair_bytes,
            ),
            # down above COMPACT_ROWS: per CTA, 16-row group and row, the products
            # of the row's (slot, 128-k unit)s, 16 f32 a unit (plain words: only the
            # CTA that wrote them reads them)
            ("dnp", BLOCKS * 2 * samples * MOE_SLOTS * (inter // 128) * 16 * 4),
        ]

    # each head's merged latent (bf16 pairs), which the head's uv tasks trade a
    # quarter each; past the regions above, whose offsets it leaves as they were
    items += [("uv_lat", samples * heads * KV_LORA // 2 * pair_bytes)]
    if samples > COMPACT_ROWS and with_indexer:
        # above 8 rows one CTA lays the scoring plan out for the grid: its words (a
        # header of 5, then four a row)
        items += [("plan", (5 + 4 * samples) * pair_bytes)]

    offset, scratch = 0, {}
    for name, size in items:
        scratch[name] = offset
        offset += _align(size)
    scratch["_bytes"] = offset

    part = npes * samples * HIDDEN * pair_bytes
    region = 2 * part
    dcp_part = (
        dcp_size * samples * (heads * V_DIM // UV_TILE) * DCP_SUMMARY_PAIRS * pair_bytes
        if dcp_size > 1
        else 0
    )
    symmetric = {
        "attn": 0,
        "ffn": region,
        "dcp": 2 * region,
        # the guard's error flags: rank r writes word r of every rank's flags
        "flags": 2 * region + 2 * dcp_part,
        "_part_stride": part,
        "_dcp_part_stride": dcp_part,
        "_bytes": 2 * region + 2 * dcp_part + FLAG_BYTES,
    }
    if tokens:
        symmetric["xin"] = symmetric["_bytes"]
        symmetric["_xin_stride"] = samples * HIDDEN * 4
        symmetric["_bytes"] += 2 * samples * HIDDEN * 4
    if with_indexer and index_rank_rows(samples, npes) < samples:
        # each row's list as the ``indices`` pairs hold it, which the row's rank
        # pushes to the others; past the regions above, whose offsets it leaves
        lists = samples * sparse_attention_topk * pair_bytes
        symmetric["lists"] = symmetric["_bytes"]
        symmetric["_lists_stride"] = lists
        symmetric["_bytes"] += 2 * lists
    return scratch, symmetric


def stage_tasks(
    samples: int,
    heads: int,
    sparse_attention_topk: int,
    with_indexer: bool = False,
    index_max_seq: int = 4096,
    expert_mxfp4: bool = False,
    inter: int = INTER,
    tokens: bool = False,
    head_rows: int = 0,
    npes: int = 1,
):
    """Return ``(stage name, task count)`` pairs in execution order; with ``tokens``
    led by the embedding rows' push. With ``head_rows`` (this rank's LM-head rows)
    the tail's instead. ``npes``: the ranks an indexer launch's rows are split among
    (``index_rank_rows``; 1: the launch selects every row)."""

    if head_rows:
        return [("lmhead", head_rows // HEAD_TILE), ("gather", BLOCKS)]
    tasks = [("embed", N_ROW_TILES)] if tokens else []
    tasks += [
        # every CTA: a tile's K head, two tiles' K rests or, with the indexer, an index
        # K or weights projection tile
        ("qkv_a", BLOCKS),
        ("q_norm", samples),
        ("cache", samples),
    ]
    if with_indexer:
        tasks += [("index_key", samples)]
    tasks += [
        ("q_b", heads * (NOPE_DIM + PE_DIM) // Q_B_TILE),
    ]
    if with_indexer:
        # index_qh: each row's query, rotated and Hadamard-transformed, 8 heads a task
        tasks += [
            ("index_q", INDEX_Q_ROWS // INDEX_TILE),
            ("index_qh", samples * INDEX_HEADS // 8),
        ]
    tasks += [("uk", heads * KV_LORA // UK_TILE)]
    if with_indexer:
        rank_rows = index_rank_rows(samples, npes)
        tasks += [
            # one task a CTA: its runs of the requests' keys
            ("index_score", BLOCKS),
            # the slices of the rows this rank selects
            ("index_slice", rank_rows * INDEX_SEL_SLICES),
        ]
        if rank_rows < samples:
            # each of this rank's rows' lists out to the other ranks, a part a task,
            # then each of theirs in
            tasks += [
                ("index_push", rank_rows * INDEX_PUSH_PARTS),
                ("index_pull", samples),
            ]
    tasks += [
        (
            "split",
            samples
            * (heads // sparse_heads_per_task(samples, heads))
            * (sparse_attention_topk // sparse_keys_per_task(samples, heads)),
        ),
        (
            "uv",
            samples * heads * (V_DIM // UV_TILE) // uv_tiles_per_task(samples, heads),
        ),
        ("o", N_ROW_TILES),
        ("router", samples * N_ROUTER),
        (
            "ug",
            (
                BLOCKS
                if samples == 1
                else samples
                * max(
                    BLOCKS,
                    ((MOE_SLOTS * inter // UG_TILE + BLOCKS - 1) // BLOCKS) * BLOCKS,
                )
                if samples <= 4
                # above 4 rows: rounds of 8-intermediate tiles of the shared expert
                # and of up to every row's routed experts
                else ((samples * TOP_K + 1) * (inter // 8) + BLOCKS - 1)
                // BLOCKS
                * BLOCKS
            ),
        ),
        ("down", HIDDEN // dn_tile(samples, expert_mxfp4)),
    ]
    return tasks


def stage_bases(
    samples: int,
    heads: int,
    sparse_attention_topk: int,
    with_indexer: bool = False,
    index_max_seq: int = 4096,
    expert_mxfp4: bool = False,
    inter: int = INTER,
):
    """Return ``{stage name: base CTA}``: task ``t`` of a stage runs on CTA
    ``(base + t) % BLOCKS``."""

    tasks = dict(
        stage_tasks(
            samples,
            heads,
            sparse_attention_topk,
            with_indexer,
            index_max_seq,
            expert_mxfp4,
            inter=inter,
        )
    )
    base, acc = {}, 0
    # the front takes every CTA (a tile's K head, or two tiles' K rests); q_norm (with
    # each row's cache task) and q_b follow on the first CTAs, split past q_b's (its
    # last few on the q_norm CTAs); the cache keeps one CTA of the sequence after
    # split, so uk (on the q_b CTAs it waits on anyway) and uv keep their CTAs
    for name in ("qkv_a", "q_norm", "q_b", "split", "cache", "uk", "uv"):
        base[name] = acc % BLOCKS
        acc += 1 if name == "cache" else tasks[name]
    base["cache"] = base["q_norm"]
    # o from split's first CTA: its tasks fill the split CTAs, free once the
    # attention ends
    base["o"] = base["split"]
    # the MoE stages keep the CTAs of a front of whole tiles
    acc = N_QKV_A + ((INDEX_DIM + INDEX_HEADS) // QKV_A_TILE if with_indexer else 0)
    for name in ("q_norm", "q_b", "split", "uk", "uv", "o", "router", "ug", "down"):
        if name in ("router", "ug", "down"):
            base[name] = acc % BLOCKS
        acc += tasks[name] + (1 if name == "split" else 0)
    if with_indexer:
        # q_b occupies exactly half the grid.  Put the second half of index-Q on
        # the complementary CTAs while q_b CTAs reuse their normalized q_lora
        # tile for the first half, instead of serializing two index-Q tiles on
        # every q_b CTA.
        base["index_q"] = (base["q_b"] + tasks["q_b"]) % BLOCKS
        # on the first CTAs of index_q's own tiles, after their tile
        base["index_qh"] = base["index_q"]
        # each row's index key on its q_norm CTA, after the CTA's index-query tile
        base["index_key"] = base["q_norm"]
        # one scoring task a CTA, numbered by its CTA
        base["index_score"] = 0
        # the selection's slices past uk's CTAs
        base["index_slice"] = (base["uk"] + tasks["uk"]) % BLOCKS
        # a list's parts go out from the CTAs of the rank's first slice tasks, a part
        # a CTA, and a row's list comes in on a CTA of its own among split's first,
        # ahead of that CTA's split tasks
        base["index_push"] = base["index_slice"]
        base["index_pull"] = base["split"]
    return base
