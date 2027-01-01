# SPDX-License-Identifier: Apache-2.0
"""A whole layer of MiniMax-M3.1-Flash's target model on gfx942 (MI300X): one
persistent launch per layer and rank, from the layer's sparse attention to the next
layer's block selection.

``key.grid`` x ``THREADS``; S rows, 8 a request. Every CTA walks the stages in order
and takes the tasks ``stage_bases`` places on it; a task waits on what earlier stages
publish (tagged pairs, ``sync``), on this GPU or, at the two seams, on every rank. A
wait only points to an earlier stage and all CTAs are resident, so every wait makes
progress, and each is bounded by the guard.

    blocks   (a program of SGLang's sparse attention a task): the layer's attention
             over the blocks the launch before selected (``stages/sparse.py``)
    merge    (a row's heads): the programs' parts -> CORE, bf16 [S, 2048], and the
             same rows as o_proj multiplies them, FP8 and block scales -> OXQ, OXS
    push     (192 x 32 columns): this rank's o_proj partial of OXQ to every rank
             (its weights' reads go out before the wait for the merged rows)
    reduce   (192): the ranks' partials in rank order -> AR
    norm     (S): the post-attention norm of AR + the residual -> XN, and the
             residual after attention -> RESM
    ...      the MLP: ``layer``'s stages from the shared expert's quantization to
             the combine (a dense layer: its MLP in the shared expert's stages)
    final    (192): the ranks' MLP partials in rank order -> FO, bf16 [S, 6144]
    norm2    (S): the next layer's input norm of FO + RESM -> the residual out, and
             the row quantized for the projection
    proj     (160 x 16 columns): the next layer's fused q / k / v + index projection
    qk       (20 heads a row, 8 a task): their norm and RoPE -> the next launch's q,
             the next layer's K, V and index K rows in SGLang's caches; the rows'
             index Q and index K also in IQN, IKN
    score    (every CTA): the next layer's block scores (``stages/index.py``, the
             step's own index Q and keys from IQN, IKN). A CTA with a projection
             or a q/k task gets here after the others and is dealt fewer blocks
             (``SCORE_DEAL``); what the scores read that the launch does not
             write goes out ahead of them, as early as it can (``run_front``)
    pick     (S, from CTA ``PICK_BASE``): a row's blocks -> the next launch's
             ``topk``

The last layer's launch (``tail="final"``) ends with the model's norm in place of
the next layer's front:

    norm2    (S): the final norm of FO + RESM -> the model's normed output and the
             residual out (what the draft model reads)

The step's first launch (``build_whole_entry``) has the tokens' embeddings in place
of a layer, then layer 0's front and block selection as above:

    embed    (192 x 32 columns): this rank's rows of the tokens' embeddings (zeros
             for a token of another rank's shard) to every rank (``stages/entry.py``)
    reduce   (192): the ranks' rows in rank order -> AR and the residual out, layer
             0's residual before its attention
    norm2    (S): layer 0's input norm of AR, without a residual; then ``proj``,
             ``qk``, ``score`` and ``pick``

Numerics. Every stage is the stage of the launch it has of its own (the sparse
attention's, ``layer``'s, the front's, the indexer's), which state theirs; what the
launch hands on is what those four launches give, run one after the other on the
same inputs. Where a stage's rows are written by an earlier stage of this launch, it
reads them in the launch's scratch once their pair is there, not in a buffer of the
host or in a cache: OXQ and OXS, RESM, FO, IQN and IKN. o_proj quantizes its input
by the K block; here the merge does that as it rounds a head (a head is a K block:
the same bytes and scales as from the stored bf16), and CORE, the attention's output
as its own launch writes it, is stored for what compares the two.
"""

import inspect
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import ARCH, GFX942
from sgl_amd_mono.common.epoch import EPOCH_MARKS
from sgl_amd_mono.common.ops import (
    CM_DEV,
    KernArgs,
    bf16_pair,
    fresh,
    peer_bases,
    rsrc,
    sload64,
)
from sgl_amd_mono.common.plan import (
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Space

from . import layer as L
from . import layout as Y
from .fp8 import BLOCK, TILE, GemmPlan, gemm_cols, gemm_weights, rows_read
from .layout import (
    ATTN_K,
    GRID,
    HIDDEN,
    ROW_LANES,
    SEAM_TASKS,
    LayerBuild,
    attn_pair,
    ffn_pair,
    first_task,
    flags_offset,
    lds_plan,
    peer_half_bytes,
    table_layout,
)
from .stages import entry as E
from .stages import front as F
from .stages import index, sparse
from .stages.linear import row_parts, stage_tid
from .stages.seam import (
    OPROJ,
    push_word,
    stage_sum,
    sum_ranks,
    task_item,
    to_ranks,
    valid_mask,
)
from .sync import (
    LAG_POINTS,
    Mailbox,
    cta_sync,
    flag_after_stores,
    load32,
    preg,
    sreg,
    store_dev,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# o_proj on the rows the merges quantized (OXQ, OXS; ``sparse.stage_merge``): a pair
# of 16-column tiles a task, which is a task of ``OPROJ``
OPROJ_Q = GemmPlan(k=ATTN_K, nt=2, rounds=1, by_step=True)
assert OPROJ.tasks == HIDDEN // (16 * OPROJ_Q.nt)

# What SGLang owns, kernel parameters in this order (its caches and tables exist only
# after the launches are built, a step's tensors change with the step); ``NUMBERS``,
# the launch's table, the scratch, the peer buffers, the rank, the epoch buffer and
# the mode follow them.
STEP_ARGS = (
    "seq_lens",  # int64 a request: its committed prefix
    "req_pool_indices",  # int64 a request: its row of r2t
    "locs",  # int64 a row: its slot of the caches (negative: a padded row)
    "positions",  # int64 a row
    "r2t",  # SGLang's req_to_token, int32 [r2t_rows, r2t_cols]
    "k_cache",  # this layer's caches, bf16 [slots, 1, 128]
    "v_cache",
    "k_pool",  # the next layer's caches, bf16 [slots, 1, 128]
    "v_pool",
    "ik_pool",
    "rope",  # SGLang's cos / sin cache in bf16, [positions, 64]
)
# the table's rows and columns, a cache's slots, the rotary cache's rows
NUMBERS = ("r2t_rows", "r2t_cols", "slots", "rope_rows")
# What the plugin holds from its build on is not a kernel parameter (a launch keeps
# one in a scalar register from its first use to its last): the launch's int64 table
# (``wtab``) names it, and a stage loads the entry where it asks for it. ``layer``'s
# weights first, as its launch has them:
TABLE = (
    *L.WEIGHTS,
    *L.SHARED_WEIGHTS,
    # the next layer's
    "norm2_w",  # input_layernorm.weight, bf16 [HIDDEN]; "final": norm.weight
    "w_qkv",  # the fused projection's weight, e4m3fnuz [2560, HIDDEN], preshuffled
    "s_qkv",  # its weight_scale_inv, f32 [2560 / 128, HIDDEN / 128]
    "q_w",  # the four per-head norm weights, bf16 [128]
    "k_w",
    "iq_w",
    "ik_w",
    # the buffers a launch hands the next: this launch reads the first three (the
    # launch before wrote them as its last three) and writes the last three
    "q",  # bf16 [S, 2048]: this layer's q
    "topk",  # int32 [S, 16]: its rows' blocks
    "res_in",  # bf16 [S, HIDDEN]: the residual before the attention
    "res_new",  # bf16 [S, HIDDEN]: the next layer's residual before its attention
    "q_out",  # bf16 [S, 2048]: the next layer's q
    "topk_out",  # int32 [S, 16]: its rows' blocks
    # a "final" launch's, in place of the last two
    "hidden",  # bf16 [S, HIDDEN]: the model's normed output
)
IDX_K_STRIDE = F.ROW_BYTES // 4  # dwords between two slots of a cache
# The kernel's parameters as the kernarg segment holds them, in the signature's order.
KERNEL_ARGS = (
    *((name, 8) for name in STEP_ARGS),
    *((name, 4) for name in NUMBERS),
    ("wtab", 8),
    ("scratch", 8),
    ("sym", 8),
    ("peers", 8),
    ("rank", 4),
    ("epoch", 8),
    ("mode", 4),
)
# What a stage set reads of them: it loads them where it starts (``common.ops.
# KernArgs``), so one is in a scalar register only while that set's stage runs.
STAGE_ARGS = {
    "core": (
        "r2t",
        "seq_lens",
        "req_pool_indices",
        "r2t_rows",
        "r2t_cols",
        "slots",
        "k_cache",
        "v_cache",
        "wtab",
    ),
    "front": (
        "positions",
        "locs",
        "rope",
        "k_pool",
        "v_pool",
        "ik_pool",
        "slots",
        "rope_rows",
        "wtab",
    ),
    "index": (
        "r2t",
        "seq_lens",
        "req_pool_indices",
        "r2t_rows",
        "r2t_cols",
        "slots",
        "ik_pool",
        "wtab",
    ),
    # the model's final norm
    "final": ("wtab",),
}
TAILS = ("front", "final")


class WholeBuild(msgspec.Struct, frozen=True):
    """One launch at one width; every field is a scalar of the JIT cache key
    (``plan.key_tuple``)."""

    rows: int
    tp: int = 4
    grid: int = GRID
    # layers 0 to 2: the dense MLP in place of the MoE
    dense: bool = False
    # what follows the MLP: the next layer's "front" and block selection, or, after
    # the last layer, the model's "final" norm
    tail: str = "front"
    # False: a failed wait keeps the launch running and leaves its error words (tests)
    stop: bool = True
    drop_mark: int = -1
    # SGLANG_AMD_MONO_FAULT_INJECT (``guard.fault_injection``): the wait that stalls
    fault_site: int = 0
    fault_after: int = 0
    # tests: 1 delays the reads that a barrier guards, 2 also leaves that barrier out
    lag_reads: int = 0
    # tests: the one point of ``sync.LAG_POINTS`` that lags (0: all of them)
    lag_point: int = 0

    def __post_init__(self):
        assert self.tail in TAILS, self.tail
        assert self.lag_reads in (0, 1, 2), self
        assert self.lag_point in (0, *LAG_POINTS), self
        # a point is named only for a launch that lags
        assert self.lag_reads or not self.lag_point, self


# The step's first launch (``build_whole_entry``). Its tensors of the step, kernel
# parameters in this order; ``NUMBERS`` and the rest follow them as in a layer's.
ENTRY_ARGS = (
    "input_ids",  # int64 a row: the step's tokens
    "seq_lens",
    "req_pool_indices",
    "locs",
    "positions",
    "r2t",
    "k_pool",  # layer 0's caches, bf16 [slots, 1, 128]
    "v_pool",
    "ik_pool",
    "rope",
)
# Its table: layer 0's front weights and what the launch hands layer 0's, by the
# names of ``TABLE``.
ENTRY_TABLE = (
    "embed_w",  # this rank's rows of embed_tokens.weight, bf16 [shard rows, HIDDEN]
    "norm2_w",
    "w_qkv",
    "s_qkv",
    "q_w",
    "k_w",
    "iq_w",
    "ik_w",
    "res_new",  # bf16 [S, HIDDEN]: the embeddings, layer 0's residual
    "q_out",
    "topk_out",
)
ENTRY_KERNEL_ARGS = (
    *((name, 8) for name in ENTRY_ARGS),
    *KERNEL_ARGS[len(STEP_ARGS) :],
)
ENTRY_STAGE_ARGS = {
    "embed": ("input_ids", "wtab"),
    "front": STAGE_ARGS["front"],
    "index": STAGE_ARGS["index"],
}


class EntryBuild(msgspec.Struct, frozen=True):
    """The step's first launch at one width; every field is a scalar of the JIT cache
    key. A rank's launch is built for its shard of the vocabulary (``entry.Shard``'s
    fields: SGLang's ``VocabParallelEmbedding.shard_indices``)."""

    rows: int
    vocab: int  # the rows of this rank's embedding weight
    org_start: int
    org_end: int
    org_padding: int = 0
    added_start: int = 0
    added_end: int = 0
    tp: int = 4
    grid: int = GRID
    stop: bool = True
    drop_mark: int = -1
    fault_site: int = 0
    fault_after: int = 0

    @property
    def shard(self) -> E.Shard:
        return E.Shard(
            vocab=self.vocab,
            org_start=self.org_start,
            org_end=self.org_end,
            org_padding=self.org_padding,
            added_start=self.added_start,
            added_end=self.added_end,
        )


def is_entry(key) -> bool:
    return isinstance(key, EntryBuild)


def table_names(key) -> tuple[str, ...]:
    """The names of a launch's table, in its order (``TABLE``, ``ENTRY_TABLE``)."""
    return ENTRY_TABLE if is_entry(key) else TABLE


def kernel_args(key) -> tuple:
    """The launch's parameters (name, bytes) in its signature's order."""
    return ENTRY_KERNEL_ARGS if is_entry(key) else KERNEL_ARGS


def layer_key(key) -> LayerBuild:
    """``layer``'s key of the launch's stages from o_proj to the MLP; of the entry
    launch: of the seam its embeddings cross."""
    if is_entry(key):
        return LayerBuild(
            rows=key.rows,
            tp=key.tp,
            grid=key.grid,
            stop=key.stop,
            drop_mark=key.drop_mark,
            fault_site=key.fault_site,
            fault_after=key.fault_after,
        )
    return LayerBuild(
        rows=key.rows,
        tp=key.tp,
        grid=key.grid,
        oproj="stage",
        shared="stage",
        dense=key.dense,
        router=not key.dense,
        routed=not key.dense,
        stop=key.stop,
        drop_mark=key.drop_mark,
        fault_site=key.fault_site,
        fault_after=key.fault_after,
    )


def core_key(key: WholeBuild) -> sparse.SparseBuild:
    return sparse.SparseBuild(rows=key.rows, grid=key.grid, stop=key.stop)


# The deal of a width's score tasks (``index.deal``), by the width: the rounds the
# workgroups with a projection task, and those with a q/k task, take their first
# block after the others (``mid_d``, ``late_d``); then the blocks a q/k workgroup
# loads the keys of before that task, and the round of the first of them
# (``late_pre``, ``late_s``; 0: none, the workgroup's q/k task comes first).
SCORE_DEAL = {
    8: (2, 5, 0, 0),
    16: (2, 5, 0, 0),
    24: (3, 8, 5, 3),
    32: (2, 8, 6, 2),
}
assert tuple(SCORE_DEAL) == Y.WIDTHS
# The first CTA of the selection's row tasks. CTA 0 is the one that waits for every
# CTA's mark at the launch's end (``layer.finish``): without a row of its own it is
# at that wait while the rows are selected, not after its own.
PICK_BASE = 1


def index_key(key) -> index.IndexBuild:
    # the workgroups that get to their scores late: the projection's (the first
    # PROJ_TASKS, ``stage_bases``) and, after them, the q/k's
    assert F.PROJ_TASKS + F.qk_tasks(key.rows) <= key.grid
    mid_d, late_d, late_pre, late_s = SCORE_DEAL[key.rows]
    return index.IndexBuild(
        rows=key.rows,
        grid=key.grid,
        fresh=True,
        stop=key.stop,
        mid=F.PROJ_TASKS,
        mid_d=mid_d,
        late=F.qk_tasks(key.rows),
        late_d=late_d,
        late_s=late_s,
        late_pre=late_pre,
    )


def kernel_name(key) -> str:
    name = f"minimax_m31_gfx942_whole_s{key.rows}_tp{key.tp}"
    if is_entry(key):
        name = (
            f"minimax_m31_gfx942_whole_entry_s{key.rows}_tp{key.tp}_v{key.vocab}"
            f"_o{key.org_start}_{key.org_end}_p{key.org_padding}"
            f"_a{key.added_start}_{key.added_end}"
        )
    if key.grid != GRID:
        name += f"_g{key.grid}"
    if not is_entry(key) and key.dense:
        name += "_dense"
    if not is_entry(key) and key.tail != "front":
        name += f"_{key.tail}"
    if not key.stop:
        name += "_nostop"
    if key.drop_mark >= 0:
        name += f"_drop{key.drop_mark}"
    if key.fault_site:
        name += f"_fault{key.fault_site}_{key.fault_after}"
    if not is_entry(key) and key.lag_reads:
        name += f"_lag{key.lag_reads}"
        if key.lag_point:
            name += f"p{key.lag_point}"
    return name


# ---------------------------------------------------------------- stage placement
def stage_order(key) -> list[tuple[str, int]]:
    """``(stage, tasks)`` in execution order. Task ``t`` of a stage runs on CTA
    ``(base + t) % key.grid`` (``stage_bases``); every CTA walks the stages in order
    (the score stage has a task set on every CTA: ``stages/index.py``)."""
    s = key.rows
    if is_entry(key):
        return [
            ("embed", SEAM_TASKS),
            ("reduce", SEAM_TASKS),
            ("norm2", s),
            ("proj", F.PROJ_TASKS),
            ("qk", F.qk_tasks(s)),
            ("pick", s),
        ]
    geo = sparse.Geo(core_key(key))
    order = [("blocks", geo.block_tasks), ("merge", geo.merge_tasks)]
    order += Y.stage_order(layer_key(key))
    order += [("norm2", s)]
    if key.tail == "front":
        order += [("proj", F.PROJ_TASKS), ("qk", F.qk_tasks(s)), ("pick", s)]
    return order


def _rows_base(key) -> int:
    """The first CTA of the tail's row tasks: the norm before the next layer's front
    on the first of the q/k's CTAs (the workgroups the deal of the score tasks takes
    for early then have no task after the MLP); the model's norm after the seam's."""
    if is_entry(key) or key.tail == "front":
        assert key.rows <= F.qk_tasks(key.rows)
        return F.PROJ_TASKS % key.grid
    return SEAM_TASKS % key.grid


def stage_bases(key) -> dict[str, int]:
    """Each stage's first CTA: ``layer``'s for its stages; the merges follow the
    block tasks' CTAs, the head rows' tasks the projection's, and the tail's rows are
    where ``_rows_base`` puts them. The selection's rows start at ``PICK_BASE``."""
    if is_entry(key):
        bases = {name: 0 for name, _ in stage_order(key)}
        bases["norm2"] = _rows_base(key)
        bases["qk"] = F.PROJ_TASKS % key.grid
        bases["pick"] = PICK_BASE % key.grid
        return bases
    geo = sparse.Geo(core_key(key))
    bases = dict(Y.stage_bases(layer_key(key)))
    bases["blocks"] = 0
    bases["merge"] = geo.block_tasks % key.grid
    bases["norm2"] = _rows_base(key)
    if key.tail == "front":
        bases["proj"] = 0
        bases["qk"] = F.PROJ_TASKS % key.grid
        bases["pick"] = PICK_BASE % key.grid
    return bases


# ---------------------------------------------------------------- scratch and LDS
def _placed(subs, data) -> dict[str, tuple[int, int]]:
    """The stage sets' layouts one after the other, then the data regions, each from
    a 256-byte boundary."""
    out, off = {}, 0
    for sub in subs:
        for name, (o, n) in sub.items():
            assert name not in out, f"two stages name a scratch region {name}"
            out[name] = (off + o, n)
        off += -(-max(o + n for o, n in sub.values()) // 256) * 256
    for name, nbytes in data:
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_layout(key) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of a width's scratch: ``layer``'s regions,
    the sparse attention's and the indexer's (their modules' ``scratch_layout``),
    then the launch's own (a "final" launch: without the indexer's and the regions
    from FXQF and FXQ on):

    mflag  [merge task]           the task's rows of CORE, OXQ and OXS are stored
    foflag [seam task]            the task's columns of FO are stored
    fxqf   [row]                  the row's FXQ and FXS are stored
    pflag  [projection task]      the task's FUSED columns are stored
    qkf    [qk task]              the task's head rows are stored
    core   bf16 [row][2048]       the attention output (no stage reads it: a check's)
    resm   bf16 [row][HIDDEN]     the residual after attention
    fo     bf16 [row][HIDDEN]     the MLP's output, reduced over the ranks
    oxq    u8 [row][2048]         the attention output quantized, o_proj's input; by
                                  step (``fp8.GemmPlan.by_step``)
    oxs    f32 [row][2048 / 128]  its block scales
    fxq    u8 [row][HIDDEN]       the next layer's normed input, quantized
    fxs    f32 [row][HIDDEN/128]  its block scales
    fused  bf16 [row][2560]       its fused projection
    iqn    bf16 [row][128]        the next layer's index Q of the step's rows
    ikn    bf16 [row][128]        its index K of the step's rows

    The entry launch: the indexer's, ARF [row][seam task], the flags from FXQF on,
    AR (bf16 [row][HIDDEN], the embeddings) and the data regions from FXQ on.
    """
    s = key.rows
    front = [
        ("fxq", s * HIDDEN),
        ("fxs", s * (HIDDEN // BLOCK) * 4),
        ("fused", s * F.FUSED * 2),
        ("iqn", s * F.ROW_BYTES),
        ("ikn", s * F.ROW_BYTES),
    ]
    if is_entry(key):
        flags = [
            ("arf", s * SEAM_TASKS),
            ("fxqf", s),
            ("pflag", F.PROJ_TASKS),
            ("qkf", F.qk_tasks(s)),
        ]
        data = [("ar", s * HIDDEN * 2), *front]
        subs = (index.scratch_layout(index_key(key)), pair_layout(flags, align=256))
        return _placed(subs, data)
    geo = sparse.Geo(core_key(key))
    subs = [Y.scratch_layout(layer_key(key)), sparse.scratch_layout(core_key(key))]
    flags = [("mflag", geo.merge_tasks), ("foflag", SEAM_TASKS)]
    data = [
        ("core", s * ATTN_K * 2),
        ("resm", s * HIDDEN * 2),
        ("fo", s * HIDDEN * 2),
        ("oxq", s * ATTN_K),
        ("oxs", s * (ATTN_K // BLOCK) * 4),
    ]
    if key.tail == "front":
        subs.append(index.scratch_layout(index_key(key)))
        flags += [("fxqf", s), ("pflag", F.PROJ_TASKS), ("qkf", F.qk_tasks(s))]
        data += front
    return _placed((*subs, pair_layout(flags, align=256)), data)


def scratch_bytes(key) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def size_reasons(r2t_rows: int, r2t_cols: int, slots: int) -> list[str]:
    """Why the launch does not address a slot table of int32 ``[r2t_rows, r2t_cols]``
    or caches of ``slots`` slots (the numbers it is told); empty where it does."""
    reasons = sparse.size_reasons(r2t_rows, r2t_cols, slots)
    for reason in index.size_reasons(r2t_rows, r2t_cols, slots, IDX_K_STRIDE):
        if reason not in reasons:
            reasons.append(reason)
    return reasons


def launch_bytes(
    key, r2t_rows: int, r2t_cols: int, slots: int, rope_rows: int
) -> dict[str, int]:
    """The bytes a launch of ``key`` reads or writes of each buffer it is given: by
    the launch's argument names, and by ``TABLE`` for the tensors its table names
    (the weights ``layer``'s stages read by ``runner.weight_bytes``), when it is told
    these table and cache sizes and ``rope_rows`` rows of the rotary cache. A launch
    addresses its buffers by these numbers, not by the tensors' shapes: the host
    holds every tensor to them before it launches, and a row's ``locs`` and
    ``positions`` are below ``slots`` and ``rope_rows``."""
    from .runner import weight_bytes

    s, reqs = key.rows, key.rows // sparse.RPR
    pool = slots * F.ROW_BYTES
    need = {
        "res_new": s * HIDDEN * 2,
        "r2t": r2t_rows * r2t_cols * 4,
        "seq_lens": reqs * 8,
        "req_pool_indices": reqs * 8,
        "locs": s * 8,
        "wtab": len(table_names(key)) * 8,
        "scratch": scratch_bytes(key),
        "sym": Y.peer_bytes(key.tp),
        "peers": key.tp * 8,
        "epoch": L.EPOCH_WORDS * 4,
        "norm2_w": HIDDEN * 2,
    }
    if is_entry(key):
        need.update(input_ids=s * 8, embed_w=key.vocab * HIDDEN * 2)
    else:
        need.update(
            q=s * ATTN_K * 2,
            topk=s * sparse.TOPK * 4,
            res_in=s * HIDDEN * 2,
            k_cache=pool,
            v_cache=pool,
            **weight_bytes(layer_key(key)),
        )
        if key.tail == "final":
            need["hidden"] = s * HIDDEN * 2
            return need
    need.update(
        q_out=s * ATTN_K * 2,
        topk_out=s * index.TOPK * 4,
        positions=s * 8,
        w_qkv=F.FUSED * HIDDEN,
        s_qkv=(F.FUSED // BLOCK) * (HIDDEN // BLOCK) * 4,
        q_w=F.ROW_BYTES,
        k_w=F.ROW_BYTES,
        iq_w=F.ROW_BYTES,
        ik_w=F.ROW_BYTES,
        rope=rope_rows * F.ROT * 2,
        k_pool=pool,
        v_pool=pool,
        ik_pool=pool,
    )
    return need


def step_args(key) -> tuple[str, ...]:
    """The step's tensors (of ``STEP_ARGS``; the entry launch: ``ENTRY_ARGS``) a
    launch of ``key`` reads or writes: a "final" launch has no next layer's caches,
    positions or rotary cache (the host passes no address for those)."""
    need = launch_bytes(key, 1, 8, 1, 1)
    names = ENTRY_ARGS if is_entry(key) else STEP_ARGS
    return tuple(name for name in names if name in need)


def check_launch(
    key,
    have: dict[str, int],
    r2t_rows: int,
    r2t_cols: int,
    slots: int,
    rope_rows: int,
) -> None:
    """Raise ValueError unless a launch of ``key`` that is told these sizes stays
    inside its buffers. ``have``: the bytes each of them holds, by the names of
    ``launch_bytes``."""
    name = kernel_name(key)
    reasons = size_reasons(r2t_rows, r2t_cols, slots)
    if reasons:
        raise ValueError(f"{name}: " + "; ".join(reasons))
    need = launch_bytes(key, r2t_rows, r2t_cols, slots, rope_rows)
    for arg, nbytes in need.items():
        if arg not in have:
            raise ValueError(f"{name}: no size given for {arg}")
        if have[arg] < nbytes:
            raise ValueError(
                f"{name} reads {nbytes} bytes of {arg}, which holds {have[arg]}"
            )


def stage_lds(key) -> dict[str, int]:
    """The 4-byte words of LDS each stage needs while it runs (``layout.lds_plan``)."""
    if is_entry(key):
        return {
            "norm": WAVES,
            "proj": F.QKV.lds_words,
            "select": index.lds_words(index_key(key)),
        }
    need = dict(L.stage_lds(layer_key(key)))
    need["core"] = sparse.lds_words(core_key(key))
    need["push"] = OPROJ_Q.lds_words  # (this launch's own ``stage_push``)
    if key.tail == "front":
        need["proj"] = F.QKV.lds_words
        need["select"] = index.lds_words(index_key(key))
    return need


class Args:
    """A stage set's arguments by name: a kernel parameter or a scratch address is a
    traced value; what the launch's table holds (``table``'s names, under the
    stage's own name for it where ``alias`` gives one) is loaded where a stage asks
    for it."""

    def __init__(self, params: dict, wtab, alias=None, table=TABLE):
        self._params, self._wtab, self._alias = params, wtab, alias or {}
        self._table = table

    def __getitem__(self, name):
        name = self._alias.get(name, name)
        if name in self._params:
            return self._params[name]
        return sload64(fx.Int64(self._wtab) + fx.Int64(8 * self._table.index(name)))


def _own(c, kind=None):
    """``c`` for one stage: its thread index goes through an opaque move, so what a
    stage derives from it (lanes, rows, columns) is not kept in registers across
    the stages after it. ``kind``: the stage set (``STAGE_ARGS``) whose arguments
    the stage takes, loaded here: the sparse attention's and the indexer's as
    ``args`` (``layer``'s stages keep the launch's), the front's and the final
    norm's as ``front_args``."""
    tid = fresh(fx.thread_idx.x)
    out = {**c, "tid": tid, "lane": tid % 64, "wave": tid // 64}
    if kind is None:
        return out
    table = table_names(c["whole"])
    stage_args = ENTRY_STAGE_ARGS if is_entry(c["whole"]) else STAGE_ARGS
    got = vars(c["ka"](*stage_args[kind]))
    wtab = got.pop("wtab")
    if kind == "core":
        out["args"] = Args({**got, "out": c["core"].value}, wtab)
    elif kind == "embed":
        out["args"] = Args(got, wtab, None, table)
    elif kind in ("front", "final"):
        out["front_args"] = Args(got, wtab, None, table)
    else:
        got["idx_k"] = got.pop("ik_pool")
        got.update(
            idx_q=c["iqn"].value,
            idx_k_new=c["ikn"].value,
            idx_k_stride=IDX_K_STRIDE,
        )
        out["args"] = Args(got, wtab, {"topk": "topk_out"}, table)
    return out


# ---------------------------------------------------------------- the stages' variants
# Each is the stage of the module it names with one thing changed: the rows it reads
# or writes are another stage's of this launch, in the scratch. What crosses the
# cards goes through ``seam``'s own functions.
@flyc.jit
def stage_push(c, task):
    """``seam.stage_push`` on the rows the merges quantized (OXQ, OXS): columns 32
    task .. of this rank's o_proj partial of every row, once every merge task
    announced its rows. The products are ``seam.stage_push``'s: it quantizes a row
    by the K block from the stored bf16, which is what the merge stored."""
    tid, a = c["tid"], c["args"]
    nb = task * OPROJ.nt
    # the weights do not wait for the rows
    pre = [gemm_weights(tid, OPROJ_Q, a["wo"], a["wos"], [nb, nb + 1])]
    if tid < c["geo"].merge_tasks:
        c["mb"].poll([(c["mflag"], tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    rows_read(c, c["oxq"], OPROJ_Q)
    gemm_cols(
        tid,
        OPROJ_Q,
        c["S"],
        c["oxq"].value,
        c["oxs"].value,
        a["wo"],
        a["wos"],
        nb,
        c["pool"],
        to_ranks(c),
        pre,
    )


@flyc.jit
def stage_norm(c, t):
    """``norm.stage_norm`` with the residual after attention in RESM: row t, once
    every seam task stored its columns of AR; XRDY[t] announces XN and RESM. In a
    dense layer's launch the task also quantizes the row, as ``norm``'s does: XQ and
    XS, then XQF[t]."""
    tid, a = c["tid"], c["args"]
    if tid < SEAM_TASKS:
        c["mb"].poll([(c["arf"], t * SEAM_TASKS + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    rows = {
        "x": c["ar"].value,
        "res": a["res_in"],
        "res_out": c["resm"].value,
        "norm_w": a["norm_w"],
    }
    quant = (None, None, None)
    if const_expr(c["key"].dense):
        quant = (c["xq"], c["xs"], c["xqf"])
    F.stage_norm(
        c, t, rows, True, c["xn"], c["xrdy"], *quant, x_cm=CM_DEV, res_out_cm=CM_DEV
    )


@flyc.jit
def stage_final(c, task):
    """``final.stage_final`` into FO: columns 32 task .., the ranks' MLP partials in
    rank order; then FOFLAG[task]."""
    live, t, cp = task_item(c, task)
    if live:
        lo, hi = sum_ranks(c, ffn_pair, t, cp)
        store_dev(
            c["fo"].value,
            t * (HIDDEN // 2) + cp,
            [bf16_pair(lo, hi).bitcast(fx.Int32)],
        )
    flag_after_stores(c, c["foflag"], task, c["tid"] == 0)


@flyc.jit
def stage_norm2(c, r):
    """The next layer's input norm of row r (``front.stage_norm``) of FO and RESM,
    once every final task stored its columns and the row's XRDY is there: the
    residual out, FXQ and FXS, then FXQF[r]. A "final" launch: the model's norm, the
    same sums on its weight: the residual out and the normed row, in the host's
    ``hidden``."""
    tid, a = c["tid"], c["front_args"]
    # one pair of XRDY is waited for below: a norm that announced the row in parts
    # (``front.stage_norm``'s ``part``) would have this stage read a row not yet whole
    assert row_parts(c, c["xrdy"]) == 1, "stage_norm2 waits for one XRDY pair a row"
    if tid < SEAM_TASKS:
        c["mb"].poll([(c["foflag"], tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    if tid == SEAM_TASKS:
        c["mb"].poll([(c["xrdy"], r, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    rows = {
        "x": c["fo"].value,
        "res": c["resm"].value,
        "res_out": a["res_new"],
        "norm_w": a["norm2_w"],
    }
    if const_expr(c["whole"].tail == "final"):
        out = SimpleNamespace(value=a["hidden"])
        F.stage_norm(c, r, rows, True, out, None, None, None, None, CM_DEV, CM_DEV)
    else:
        # the fused projection reads these rows: they are laid out as its plan says
        F.stage_norm(
            c,
            r,
            rows,
            True,
            None,
            None,
            c["fxq"],
            c["fxs"],
            c["fxqf"],
            CM_DEV,
            CM_DEV,
            by_step=F.QKV.by_step,
        )


@flyc.jit
def stage_proj(c, task):
    """``front.stage_proj`` on the rows ``stage_norm2`` quantized."""
    a = c["front_args"]
    w = {"w": a["w_qkv"], "ws": a["s_qkv"]}
    F.stage_proj(c, task, w, c["fxq"], c["fxs"], c["fxqf"], c["fused"], c["pflag"])


@flyc.jit
def stage_qk(c, task):
    """``front.stage_qk`` with the rows the indexer reads in this launch: the wave's
    (row, head) pair of task ``task`` at device scope, the index Q into IQN, the
    index K into the cache and into IKN; then QKF[task]."""
    a = c["front_args"]
    tid = stage_tid(c)
    _, pair = F.qk_pair(tid, c["S"], task)
    tile0 = (pair % F.SLOTS) * (F.HEAD // TILE)
    names = ("q_w", "k_w", "iq_w", "ik_w", "rope", "positions", "locs", "rope_rows")
    rows = {name: a[name] for name in names}
    # what does not come from the projection does not wait for it
    ahead = F.qk_inputs(tid, c["S"], task, rows)
    c["mb"].poll([(c["pflag"], tile0 + t, 1) for t in range(F.HEAD // TILE)])
    c["mb"].acquire(Space.SCRATCH)
    out = {
        "fused": c["fused"].value,
        "q_out": a["q_out"],
        "iq_out": c["iqn"].value,
        "k_pool": a["k_pool"],
        "v_pool": a["v_pool"],
        "ik_pool": a["ik_pool"],
        "slots": a["slots"],
    }
    F.qk_rows(
        tid, c["S"], task, out, CM_DEV, ahead, out_cm=CM_DEV, ik_new=c["ikn"].value
    )
    flag_after_stores(c, c["qkf"], task, c["tid"] == 0)


@flyc.jit
def wait_qk(c):
    """The wait before the indexer's scores: every qk task stored its head rows."""
    if c["tid"] < F.qk_tasks(c["S"]):
        c["mb"].poll([(c["qkf"], c["tid"], 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()


# ---------------------------------------------------------------- the entry's stages
def _embed_to_ranks(c):
    """``emit`` of ``entry.embed_cols``: a bf16 pair of this rank's embeddings to
    every rank's ATTN (the pairs the seam's sum reads)."""

    def emit(row, pair, word):
        push_word(c, attn_pair, row, pair, word)

    return emit


@flyc.jit
def stage_embed(c, task):
    """Columns 32 task .. of the embeddings of the step's tokens from this rank's
    shard of the vocabulary (``entry.embed_cols``), to every rank."""
    a = c["args"]
    E.embed_cols(
        c["tid"],
        c["S"],
        a["input_ids"],
        a["embed_w"],
        c["whole"].shard,
        task,
        _embed_to_ranks(c),
    )


@flyc.jit
def stage_embed_sum(c, task):
    """``seam.stage_sum`` of the embeddings, which are layer 0's residual too:
    columns 32 task .., the ranks' rows in rank order -> AR and the host's
    ``res_new``, then ARF[row][task]."""
    tid = c["tid"]
    res_new = c["args"]["res_new"]
    live, t, cp = task_item(c, task)
    if live:
        lo, hi = sum_ranks(c, attn_pair, t, cp)
        word = bf16_pair(lo, hi).bitcast(fx.Int32)
        store_dev(c["ar"].value, t * (HIDDEN // 2) + cp, [word])
        bo.buffer_store(
            word, rsrc(res_new, c["S"] * HIDDEN * 2), t * (HIDDEN // 2) + cp
        )
    cta_sync(drain=True)
    if live & (tid % ROW_LANES == 0):
        c["mb"].publish(c["arf"], t * SEAM_TASKS + task, fx.Int32(1))


@flyc.jit
def stage_norm0(c, r):
    """Layer 0's input norm of row r of the embeddings (``front.stage_norm`` without
    a residual), once every seam task stored its columns of AR: FXQ and FXS, then
    FXQF[r]."""
    tid, a = c["tid"], c["front_args"]
    if tid < SEAM_TASKS:
        c["mb"].poll([(c["arf"], r * SEAM_TASKS + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    rows = {"x": c["ar"].value, "norm_w": a["norm2_w"]}
    # the fused projection reads these rows: they are laid out as its plan says
    F.stage_norm(
        c,
        r,
        rows,
        False,
        None,
        None,
        c["fxq"],
        c["fxs"],
        c["fxqf"],
        CM_DEV,
        by_step=F.QKV.by_step,
    )


# ---------------------------------------------------------------- a CTA's walk
@flyc.jit
def _embed(c, bid):
    base, grid = c["bases"], c["grid"]
    for task in range(first_task(bid, base["embed"], grid), SEAM_TASKS, grid):
        stage_embed(c, task)
    gpu.barrier()
    for task in range(first_task(bid, base["reduce"], grid), SEAM_TASKS, grid):
        stage_embed_sum(c, task)
    gpu.barrier()


@flyc.jit
def _norm0(c, bid):
    for r in range(first_task(bid, c["bases"]["norm2"], c["grid"]), c["S"], c["grid"]):
        stage_norm0(c, r)


@flyc.jit
def _merges(c, bid):
    base, grid = c["bases"], c["grid"]
    for task in range(first_task(bid, base["merge"], grid), c["geo"].merge_tasks, grid):
        # (with the rows as o_proj takes them: ``stage_push`` reads OXQ and OXS)
        sparse.stage_merge(c, task, CM_DEV, (c["oxq"], c["oxs"], c["S"]))
        flag_after_stores(c, c["mflag"], task, c["tid"] == 0)


@flyc.jit
def _seam(c, bid):
    s, base, grid = c["S"], c["bases"], c["grid"]
    for task in range(first_task(bid, base["push"], grid), SEAM_TASKS, grid):
        stage_push(c, task)
    gpu.barrier()
    for task in range(first_task(bid, base["reduce"], grid), SEAM_TASKS, grid):
        stage_sum(c, task)
    gpu.barrier()
    for t in range(first_task(bid, base["norm"], grid), s, grid):
        stage_norm(c, t)


@flyc.jit
def _mlp(c, bid):
    """``layer``'s stages from the shared expert's quantization to the combine, then
    the second seam's sum."""
    L.run_mlp(c, bid)
    for task in range(
        first_task(bid, c["bases"]["final"], c["grid"]), SEAM_TASKS, c["grid"]
    ):
        stage_final(c, task)


@flyc.jit
def _norm2(c, bid):
    for r in range(first_task(bid, c["bases"]["norm2"], c["grid"]), c["S"], c["grid"]):
        stage_norm2(c, r)


@flyc.jit
def _proj(c, bid):
    for task in range(
        first_task(bid, c["bases"]["proj"], c["grid"]), F.PROJ_TASKS, c["grid"]
    ):
        stage_proj(c, task)


@flyc.jit
def _qk(c, bid):
    for task in range(
        first_task(bid, c["bases"]["qk"], c["grid"]), F.qk_tasks(c["S"]), c["grid"]
    ):
        stage_qk(c, task)


@flyc.jit
def _pick(c, bid):
    for r in range(first_task(bid, c["bases"]["pick"], c["grid"]), c["S"], c["grid"]):
        index.stage_select(c, r)


def run_whole(c0, bid):
    """The stages in a CTA's order."""
    grid = c0["grid"]
    if c0["whole"].tail == "front":
        # what the next layer's block selection reads of the requests goes out with
        # the launch's first loads (``run_front``)
        c0 = {**c0, "idx_in": index.issue_inputs(_own(c0, "index"))}
    # the attention: its block tasks wait for nothing
    c = _own(c0, "core")
    sparse.stage_blocks(c, first_task(bid, c0["bases"]["blocks"], grid))
    gpu.barrier()
    c = _own(c0, "core")
    _merges(c, bid)
    gpu.barrier()
    # o_proj, the first seam and the post-attention norm
    _seam(_own(c0), bid)
    gpu.barrier()
    # the MLP and the second seam
    _mlp(_own(c0), bid)
    gpu.barrier()
    if c0["whole"].tail == "final":
        # the model's norm
        c = _own(c0, "final")
        _norm2(c, bid)
        return
    # the next layer's front
    c = _own(c0, "front")
    _norm2(c, bid)
    gpu.barrier()
    run_front(c0, bid)


@flyc.jit
def _score_two(c, st, bid):
    """The scores, once the launch's q/k tasks are placed: what a wave's first block
    reads that this launch does not write (its keys in the cache) goes out before
    the wait for the step's head rows. A workgroup that got here early (it has no
    projection task and no q/k task) loads that block in the MFMA's layout, the
    others as it lies in the pool; then every wave's later blocks and the flag. A
    workgroup's waves all take one branch."""
    key = c["index"]
    if bid >= key.mid + key.late:
        index.issue_keys_direct(c, st)
        rocdl.sched_barrier(0)
        wait_qk(c)
        index.run_first(c, st, True)
    else:
        index.issue_keys(c, st)
        rocdl.sched_barrier(0)
        wait_qk(c)
        index.run_first(c, st, False)
    index.run_rest(c, st, bid)


@flyc.jit
def _tail_pre(cf, ci, st, bid):
    """The q/k tasks and the scores of a width whose deal has ``late_pre`` blocks, in
    a branch a class of workgroups (three conditions of which a workgroup meets one,
    each a branch of its own: an if / else chain is laid out in an order of the
    compiler's choosing, and what one branch still uses holds its registers through
    the ones before it).

    A workgroup with a q/k task (the ``late``): its early blocks' keys go out, then
    its q/k task, which waits for the projection meanwhile; the keys are in by the
    time it runs and are scored once every q/k task is done. The others have no q/k
    task and do what ``_score_two`` does. ``cf``, ``ci``: the front's and the
    indexer's contexts."""
    key = ci["index"]
    if (bid >= key.mid) & (bid < key.mid + key.late):
        rows = index.issue_keys_late(ci, st, bid)
        rocdl.sched_barrier(0)
        _qk(cf, bid)
        gpu.barrier()
        wait_qk(ci)
        index.run_first(ci, {**st, "rows": rows}, False)
    if bid >= key.mid + key.late:
        gpu.barrier()
        index.issue_keys_direct(ci, st)
        rocdl.sched_barrier(0)
        wait_qk(ci)
        index.run_first(ci, st, True)
    if bid < key.mid:
        gpu.barrier()
        index.issue_keys(ci, st)
        rocdl.sched_barrier(0)
        wait_qk(ci)
        index.run_first(ci, st, False)
    index.run_rest(ci, st, bid)


def run_front(c0, bid):
    """A layer's front from its projection on, then its block selection, on the rows
    a norm stage of the launch quantized. What the selection's scores read that this
    launch does not write goes out as early as it can: the requests' inputs at the
    launch's start (``c0["idx_in"]``), each wave's first block's slots here, before
    the projection, and that block's keys when the workgroup has no earlier stage's
    task left (``_score_two``; ``_tail_pre`` where the width's deal has blocks ahead
    of the q/k tasks)."""
    st = index.issue_plan(_own(c0, "index"), bid, c0["idx_in"])
    c = _own(c0, "front")
    _proj(c, bid)
    gpu.barrier()
    if c0["index"].late_pre:
        c = _own(c0, "index")
        _tail_pre(_own(c0, "front"), c, st, bid)
    else:
        c = _own(c0, "front")
        _qk(c, bid)
        gpu.barrier()
        c = _own(c0, "index")
        _score_two(c, st, bid)
    c = _own(c0, "index")
    _pick(c, bid)


def run_entry(c0, bid):
    """The entry launch's stages in a CTA's order."""
    c0 = {**c0, "idx_in": index.issue_inputs(_own(c0, "index"))}
    # the embeddings and their sum over the ranks
    _embed(_own(c0, "embed"), bid)
    # layer 0's front and block selection
    c = _own(c0, "front")
    _norm0(c, bid)
    gpu.barrier()
    run_front(c0, bid)


def build_whole_layer(key: WholeBuild):
    """The ``@flyc.jit`` launcher of one rank's launch ``key``.

    launch(seq_lens, req_pool_indices, locs, positions, r2t, k_cache, v_cache,
    k_pool, v_pool, ik_pool, rope, r2t_rows, r2t_cols, slots, rope_rows, wtab,
    scratch, sym, peers, rank, epoch, mode, stream): ``STEP_ARGS`` and ``NUMBERS``; ``wtab``: the
    launch's int64 table (``TABLE``: the layer's weights, the next layer's, and the
    buffers of the step's width that a launch hands the next); ``scratch``:
    ``scratch_bytes`` of this width, uncached; ``sym`` / ``peers``: this rank's peer
    buffer and every rank's (``layout.peer_bytes``); ``epoch``: ``layer.EPOCH_WORDS``
    int32, the guard block first; ``mode``: 0 returns at once (the build's compile).
    The launch addresses every buffer by the numbers it is told: ``check_launch``
    holds the tensors to them first. A "final" launch reads ``step_args(key)`` of the
    step's tensors, and neither ``rope_rows`` nor the others' parameters.
    """
    assert GFX942, f"minimax_m31/gfx942 builds for gfx942 (MI300X), not for {ARCH}"
    s, tp = key.rows, key.tp
    assert tp <= guard.FLAG_WORDS
    lkey, skey, ikey = layer_key(key), core_key(key), index_key(key)
    geo = sparse.Geo(skey)
    layout = scratch_layout(key)
    plan = lds_plan(lkey, stage_lds(key))
    half = peer_half_bytes(tp)
    bases = stage_bases(key)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None
    keep_words, pool_words = plan["keep"], plan["pool"]
    assert all(n <= THREADS for n in (geo.merge_tasks, F.qk_tasks(s), key.grid))
    assert EPOCH_MARKS + key.grid <= L.EPOCH_WORDS

    @fx.struct
    class Lds:
        keep: fx.Array[fx.Int32, keep_words, 16]
        pool: fx.Array[fx.Float32, pool_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kwhole(
        seq_lens: Int64,
        req_pool_indices: Int64,
        locs: Int64,
        positions: Int64,
        r2t: Int64,
        k_cache: Int64,
        v_cache: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        rope_rows: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=flags_offset(tp),
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            if mode != 0:
                bid = fx.block_idx.x
                tid = fx.thread_idx.x
                lds = fx.SharedAllocator().allocate(Lds).peek()
                ep = load32(epoch, 0, "agent")
                tag = ep + 1
                raw = peer_bases(peers, tp)
                # a launch's pairs go to its parity's half: a rank's next launch
                # does not write what a slower rank still reads
                par = fx.Int64(ep & 1) * fx.Int64(half)
                c = {
                    "key": lkey,
                    "S": s,
                    "tp": tp,
                    "grid": key.grid,
                    "bases": bases,
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "rank": rank,
                    "mb": Mailbox(tag),
                    # a stage's own LDS, and what the launch keeps
                    "pool": lds.pool.ptr,
                    "red": lds.pool.ptr,
                    "tile": fx.recast_iter(fx.Int32, lds.pool.ptr),
                    "tab": lds.keep.ptr,
                    "own": preg(sym + par, 0, "peer"),
                    "peer": [preg(b + par, 0, "peer") for b in raw],
                    "T": table_layout(lkey),
                    "whole": key,
                    "sparse": skey,
                    "geo": geo,
                    "index": ikey,
                    "out_bytes": s * ATTN_K * 2,
                }
                for region, (off, nbytes) in layout.items():
                    c[region] = sreg(scratch, off, region)
                    c[region + "_bytes"] = nbytes
                # ``layer``'s stages: their ``slots`` is the rows' cache slots. The
                # other stage sets load their own arguments (``_own``)
                c["ka"] = KernArgs(KERNEL_ARGS)
                c["args"] = Args({"slots": locs}, wtab)
                c["vmask"] = valid_mask(c)
                run_whole(c, bid)
                L.finish(c, epoch, ep, tag)

    @flyc.jit
    def launch(
        seq_lens: Int64,
        req_pool_indices: Int64,
        locs: Int64,
        positions: Int64,
        r2t: Int64,
        k_cache: Int64,
        v_cache: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        rope_rows: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kwhole(
            seq_lens,
            req_pool_indices,
            locs,
            positions,
            r2t,
            k_cache,
            v_cache,
            k_pool,
            v_pool,
            ik_pool,
            rope,
            r2t_rows,
            r2t_cols,
            slots,
            rope_rows,
            wtab,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            mode,
        ).launch(grid=(key.grid,), block=(THREADS,), stream=stream)

    # the stages load their arguments at the offsets ``KERNEL_ARGS`` gives them
    params = inspect.signature(launch.func).parameters
    takes = [(n, 8 if p.annotation is Int64 else 4) for n, p in params.items()]
    assert takes[:-1] == list(KERNEL_ARGS), "KERNEL_ARGS is the kernel's signature"
    return launch


def build_whole_entry(key: EntryBuild):
    """The ``@flyc.jit`` launcher of one rank's entry launch ``key``.

    launch(input_ids, seq_lens, req_pool_indices, locs, positions, r2t, k_pool,
    v_pool, ik_pool, rope, r2t_rows, r2t_cols, slots, rope_rows, wtab, scratch, sym,
    peers, rank, epoch, mode, stream): ``ENTRY_ARGS`` (the step's tokens, then a
    layer launch's tensors of the step but its own layer's caches: the caches are
    layer 0's) and ``NUMBERS``; ``wtab``: the launch's int64 table (``ENTRY_TABLE``);
    the rest as ``build_whole_layer`` has them. The launch writes the table's
    ``res_new`` (the embeddings, bf16 [S, HIDDEN]: layer 0's residual), ``q_out``
    and ``topk_out`` (layer 0's q and blocks) and layer 0's rows of the caches:
    what layer 0's launch reads as ``res_in``, ``q`` and ``topk``. ``check_launch``
    holds the tensors to the bytes it addresses first.
    """
    assert GFX942, f"minimax_m31/gfx942 builds for gfx942 (MI300X), not for {ARCH}"
    s, tp = key.rows, key.tp
    assert tp <= guard.FLAG_WORDS and s <= E.MAX_ROWS
    lkey, ikey = layer_key(key), index_key(key)
    layout = scratch_layout(key)
    plan = lds_plan(lkey, stage_lds(key))
    half = peer_half_bytes(tp)
    bases = stage_bases(key)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None
    keep_words, pool_words = plan["keep"], plan["pool"]
    assert all(n <= THREADS for n in (F.qk_tasks(s), key.grid))
    assert EPOCH_MARKS + key.grid <= L.EPOCH_WORDS

    @fx.struct
    class Lds:
        keep: fx.Array[fx.Int32, keep_words, 16]
        pool: fx.Array[fx.Float32, pool_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kentry(
        input_ids: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        locs: Int64,
        positions: Int64,
        r2t: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        rope_rows: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=flags_offset(tp),
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            if mode != 0:
                bid = fx.block_idx.x
                tid = fx.thread_idx.x
                lds = fx.SharedAllocator().allocate(Lds).peek()
                ep = load32(epoch, 0, "agent")
                tag = ep + 1
                raw = peer_bases(peers, tp)
                # a launch's pairs go to its parity's half, as a layer launch's
                par = fx.Int64(ep & 1) * fx.Int64(half)
                c = {
                    "key": lkey,
                    "S": s,
                    "tp": tp,
                    "grid": key.grid,
                    "bases": bases,
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "rank": rank,
                    "mb": Mailbox(tag),
                    "pool": lds.pool.ptr,
                    "own": preg(sym + par, 0, "peer"),
                    "peer": [preg(b + par, 0, "peer") for b in raw],
                    "whole": key,
                    "index": ikey,
                }
                for region, (off, nbytes) in layout.items():
                    c[region] = sreg(scratch, off, region)
                    c[region + "_bytes"] = nbytes
                # every stage set loads its own arguments (``_own``)
                c["ka"] = KernArgs(ENTRY_KERNEL_ARGS)
                run_entry(c, bid)
                L.finish(c, epoch, ep, tag)

    @flyc.jit
    def launch(
        input_ids: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        locs: Int64,
        positions: Int64,
        r2t: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        rope_rows: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kentry(
            input_ids,
            seq_lens,
            req_pool_indices,
            locs,
            positions,
            r2t,
            k_pool,
            v_pool,
            ik_pool,
            rope,
            r2t_rows,
            r2t_cols,
            slots,
            rope_rows,
            wtab,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            mode,
        ).launch(grid=(key.grid,), block=(THREADS,), stream=stream)

    # the stages load their arguments at the offsets ``ENTRY_KERNEL_ARGS`` gives them
    params = inspect.signature(launch.func).parameters
    takes = [(n, 8 if p.annotation is Int64 else 4) for n, p in params.items()]
    assert takes[:-1] == list(ENTRY_KERNEL_ARGS), "ENTRY_KERNEL_ARGS is the signature"
    return launch


def build_launch(key):
    """The launcher of ``key``: a layer's launch or the entry launch."""
    return build_whole_entry(key) if is_entry(key) else build_whole_layer(key)
