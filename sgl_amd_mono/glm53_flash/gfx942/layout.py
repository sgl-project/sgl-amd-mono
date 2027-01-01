# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm at ca328e297b (Apache-2.0):
# vllm/models/glm5next/amd/ops/mono/ffn/layout.py, itself adapted from
# ROCm/aiter#6173 at c39b56c36 (Apache-2.0 License),
# Copyright (c) 2025 FlyDSL Project Contributors:
# aiter/ops/flydsl/kernels/glm5_mono/glm/layout.py

"""Compile-time storage layout and CTA schedule of the GLM-5.3-Flash layer launch on
gfx942 (MI300X), and the launch's budget there: a workgroup's 64 KB of LDS and the 256
vector registers a wave of a resident workgroup may use (``lds_plan``,
``check_descriptor``). A sparse-attention layer has no launch on gfx942 (``NO_DSA``):
the functions keep gfx950's arguments, which the spec passes on every ISA, and refuse
the kind."""

import struct

from sgl_amd_mono.common.arch import LDS_BYTES_BY_ISA

from .config import (
    ACT_BLOCK,
    HC_MULT,
    HIDDEN,
    KDA_DIM,
    MOE_SLOTS,
    N_EXPERTS,
    TOP_K,
    VOCAB,
    FlashShard,
)
from .tiles import (
    BLOCKS,
    POLL_MAX,
    ROUTER_TILE,
    ROW_TILE,
    THREADS,
    UG_TILE,
    WAVES,
)

# gfx942: a workgroup's LDS, this ISA's whatever the process's target. LLVM only prints
# when a kernel's static LDS is past it and still writes the code, so the builder
# asserts it (``lds_plan``).
LDS_BYTES = LDS_BYTES_BY_ISA["gfx942"]
LDS_WORDS = LDS_BYTES // 4
# The vector registers a wave of this launch may use, accumulators included: a
# workgroup is 8 waves on a compute unit's 4 SIMDs, two waves a SIMD, and a SIMD's
# register file holds 512. Past it the 256 workgroups are not all resident, and the
# launch's waits never end.
REGISTERS = 256
# LDS words of bf16 rows a projection task stages at once (48 KB: the 6 rows of a
# one-request step's layer input; the launch's other regions take under 16 KB at
# every width): a task whose rows take more runs them in groups, its weights kept in
# registers between the groups
STAGE_WORDS = 12288
# why a MoE key without expert parallel, a key of the expert-major MoE without it and
# a sparse-attention key are refused
NO_TP_MOE = (
    "gfx942: the MoE is built under expert parallel only (experts = 288 / tp whole "
    "routed experts a rank); experts sliced by TP have no stages here"
)
NO_GROUPED = (
    "gfx942: the expert-major MoE is built under expert parallel only (experts "
    "sliced by TP have no stages here)"
)
NO_DSA = (
    "gfx942: a sparse-attention layer has no launch (the step runs SGLang's own layer "
    "for it between the launches: gfx942/forward.py)"
)


def staged_rows(samples: int, k: int) -> int:
    """Rows of a bf16 [k] vector a task stages in LDS at once."""
    return max(1, min(samples, STAGE_WORDS // (k // 2)))


def row_groups(samples: int, per: int) -> list:
    """``(first row, rows)`` of each group of ``per`` rows."""
    return [(b, min(per, samples - b)) for b in range(0, samples, per)]


# rows of a projection task: one MFMA tile, or one tile a wave when K is 128
IN_TILE = 16
FGB_TILE = 16 * WAVES
O_TILE = 16
# a dense up/gate task: 16 gate rows and the same 16 up rows, the whole K
DUG_TILE = 16
# an LM-head tile: 16 vocabulary rows, the whole K
HEAD_TILE = 16

# kpool pools a sparse-attention score task covers: the spec sizes its ``max_pools``
# with it on every ISA
POOLS_PER_TASK = 256


# per-step row table for the step's sparse-attention launches (int32 [S, ROW_WORDS]):
# the token launch writes it, as on gfx950
ROW_POS, ROW_SLOT, ROW_POOL_SLOT, ROW_TAIL_SLOT, ROW_BT = range(5)
ROW_WORDS = 8
# entries of the int64 step-input table of a launch from the step's tokens: the token
# ids (int32 words an id), this rank's embedding rows and the vocabulary range they
# hold, the step's positions, MLA slots and request rows (words an entry), its row
# count, and the KDA slot and row tables the step's later launches read
STEP_TAB = (
    "ids",
    "ids_words",
    "emb",
    "vocab_lo",
    "vocab_hi",
    "positions",
    "positions_words",
    "out_cache_loc",
    "loc_words",
    "req_pool_indices",
    "rpi_words",
    "n_rows",
    "slots",
    "rows",
)
# the step-input table's int32 entries (the rest are pointers)
STEP_COUNTS = frozenset(
    name for name in STEP_TAB if name.endswith(("_words", "_lo", "_hi", "_rows"))
)

# The marks of a timeline build (``FlashBuild.timeline``), in the order a CTA takes
# them: a mark's index is its word in the CTA's row. A stage's mark is taken by every
# CTA as it leaves the stage (at once by one without a task there); an ``_in`` mark by
# a CTA with a task there, once the task's inputs arrived (its first wait is over);
# ``inproj_mid``: a CTA's first projection task is done; ``kda_upd``: a KDA task's
# state updates are; ``down`` / ``reduce_in`` / ``reduce``: a CTA's FFN output tile is
# computed, the ranks' partials of it arrived, their sum is stored.
TL_MARKS = (
    "entry",
    "epoch",
    "aseam_in",
    "aseam",
    "agate",
    "inproj_in",
    "inproj_mid",
    "inproj",
    "fgb_in",
    "fgb",
    "kda_in",
    "kda_upd",
    "kda",
    "oproj_in",
    "oproj",
    "seam_in",
    "seam",
    "gate",
    "router_in",
    "router",
    "route",
    "ug",
    "midq",
    "dug_in",
    "dug",
    "down",
    "reduce_in",
    "reduce",
    "hpost",
    "lmhead_in",
    "lmhead",
    "gather_in",
    "end",
)

# a box: each consumer CTA's own 128-byte lines, a word a producer in a line's first
# 16 words (one s_load_dwordx16)
BOX_LINE = 128
BOX_WORDS = 16


def box_lines(producers: int) -> int:
    return -(-producers // BOX_WORDS)


N_ROW_TILES = HIDDEN // ROW_TILE
# mix projection outputs (pre, post, comb) plus one sum of squares a tile
N_MIX = HC_MULT * (2 + HC_MULT)
PMIX = N_MIX + 1
N_ROUTER = N_EXPERTS // ROUTER_TILE
# the FFN input row's FP8 blocks: one f32 scale each
XQ_BLOCKS = HIDDEN // ACT_BLOCK
assert N_EXPERTS % ROUTER_TILE == 0


def sample_wave_batches(samples: int) -> int:
    return (samples + WAVES - 1) // WAVES


def mid_row(inter: int, shared_inter: int = 0) -> int:
    """Values of a row's mid: its 8 routed slots' and the shared expert's."""
    return TOP_K * inter + (shared_inter or inter)


def ep_ug_tasks(samples: int, inter: int, shared_inter: int) -> int:
    """Up/gate tasks of the expert-parallel MoE: a (row, slot)'s 16 intermediate
    values (their gate and up rows), the shared expert's first, then the 8 routed
    slots' (a slot of another rank's expert has tasks too: they return at once)."""
    return samples * ((shared_inter or inter) + TOP_K * inter) // UG_TILE


# The expert-major MoE under expert parallel (``FlashBuild.grouped`` with ``experts``):
# a unit is the rows that pick one of the rank's experts (the shared expert's: every
# row), the columns of one MFMA tile, so the expert's weights are read once for all of
# them. A unit holds at most this many rows: their FP8 input is staged together.
EP_UNIT_ROWS = 12


def ep_unit_rows(samples: int) -> int:
    """Rows of a unit of the expert-major expert-parallel MoE (an expert more rows
    pick runs in several units)."""
    return min(samples, EP_UNIT_ROWS)


def ep_units_max(samples: int, experts: int) -> int:
    """A bound on the routed units of the expert-major expert-parallel MoE: the
    rank's experts the step's rows pick, ``ep_unit_rows`` picks a unit."""
    routed = samples * TOP_K
    cap = ep_unit_rows(samples)
    return min(experts, routed) + (0 if cap >= samples else routed // cap)


def ep_ug_split(cta, tasks, ctas: int):
    """``(lo, hi)``: CTA ``cta``'s up/gate tasks of the expert-major expert-parallel
    MoE. The step's ``tasks`` tasks (the units' tiles, in unit order) are cut into
    ``ctas`` ranges in CTA order whose sizes differ by at most one, so every CTA reads
    an equal share of the weights and stages a unit's rows once for its tiles of the
    unit. Plain ints, or the kernel's run-time ones."""
    return cta * tasks // ctas, (cta + 1) * tasks // ctas


def ep_xq_chunks(cap: int) -> list:
    """``(first column, end)`` of each poll that stages the FP8 input rows of a unit's
    columns for an up/gate task: the first column alone (a unit of one row polls what
    the row-major task polls), then as many columns as one poll holds (a row is
    HIDDEN / 4 / THREADS words a thread and one scale word)."""
    per = POLL_MAX // (HIDDEN // 4 // THREADS + 1)
    return [(0, 1)] + [(j, min(j + per, cap)) for j in range(1, cap, per)]


def ep_mid_chunks(cap: int, k: int) -> list:
    """``(first column, end, two-word loads a thread)`` of each poll that stages the
    FP8 mid (``k`` values a column) of a unit's columns for a down task: one load a
    thread for the first columns (a unit of one row polls what the row-major task
    polls a slot), then two."""
    loads = k // 8
    per = THREADS // loads
    chunks, j0 = [], 0
    while j0 < cap:
        j1 = min(cap, j0 + (1 if j0 < 2 * per else 2) * per)
        chunks.append((j0, j1, -(-(j1 - j0) * loads // THREADS)))
        j0 = j1
    return chunks


def ep_route_words(samples: int, experts: int) -> int:
    """LDS words of the expert-major expert-parallel MoE's route table: each of the
    rank's experts' row mask and first pick, the units, the picks by expert then row,
    the scan's wave sums and the unit count."""
    return 2 * experts + ep_units_max(samples, experts) + samples * TOP_K + WAVES + 1


def _align(size: int, alignment: int = 256) -> int:
    return (size + alignment - 1) // alignment * alignment


def layout(
    samples: int,
    npes: int,
    inter: int,
    kda: bool = False,
    dsa: bool = False,
    max_pools: int = 0,
    dense: bool = False,
    head: bool = False,
    x_in: bool = False,
    grouped: bool = False,
    experts: int = 0,
    shared_inter: int = 0,
):
    """Byte offsets of the per-rank scratch and the symmetric peer buffer (with
    ``x_in`` a region for the ranks' partials of the layer input; with ``experts``
    the row's mid holds its 8 routed slots of width ``inter``, then the shared
    expert's of width ``shared_inter``, and ``local`` each row's slots on this
    rank: the same scratch row-major and expert-major (``grouped``), which keeps a
    tile's terms in LDS)."""
    from sgl_amd_mono.common.guard import FLAG_BYTES

    assert not dsa, NO_DSA
    assert not grouped or experts, NO_GROUPED
    pair_bytes = 8
    shard = FlashShard(npes)
    if head:
        # the contracted rows (bf16 pairs) and their tiles' sums of squares; every
        # rank's logits (bf16 pairs, [S, VOCAB]) in the symmetric buffer, in two slots
        # by launch parity: a peer's next tail never writes the slot a slow rank
        # still gathers
        scratch, offset = {}, 0
        for name, size in (
            ("hc", samples * HIDDEN // 2 * pair_bytes),
            ("hss", samples * N_ROW_TILES * pair_bytes),
        ):
            scratch[name] = offset
            offset += _align(size)
        scratch["_bytes"] = offset
        logits = _align(samples * VOCAB // 2 * pair_bytes)
        return scratch, {
            "logits": 0,
            "_logits_stride": logits,
            "attn": 0,
            "ffn": 0,
            "_part_stride": 0,
            "flags": 2 * logits,
            "_bytes": 2 * logits + FLAG_BYTES,
        }
    items = []
    if kda:
        items = [
            ("rnew_a", samples * HC_MULT * HIDDEN // 2 * pair_bytes),
            ("pmix_a", samples * N_ROW_TILES * PMIX * pair_bytes),
            ("a_in", samples * HIDDEN // 2 * pair_bytes),
            ("box_a_in", BLOCKS * box_lines(samples) * BOX_LINE),
            ("mix_a", samples * HC_MULT * (1 + HC_MULT) * pair_bytes),
        ]
    if kda:
        items += [
            ("proj", samples * shard.kda_in_rows * pair_bytes),
            ("gates", samples * 2 * shard.kda_proj * pair_bytes),
            ("o_in", samples * shard.kda_proj // 2 * pair_bytes),
            ("box_o_in", BLOCKS * box_lines(samples * shard.kda_heads) * BOX_LINE),
        ]
    items += [
        ("rnew", samples * HC_MULT * HIDDEN // 2 * pair_bytes),
        ("pmix", samples * N_ROW_TILES * PMIX * pair_bytes),
        ("a", samples * HIDDEN // 2 * pair_bytes),
        ("box_a", BLOCKS * box_lines(samples) * BOX_LINE),
    ]
    if dense:
        # the dense MLP's mid (bf16 pairs)
        items += [("dmid", samples * shard.dense_inter // 2 * pair_bytes)]
    else:
        items += [
            ("scores", samples * N_EXPERTS * pair_bytes),
            # the FFN input row as FP8 (4 values a word) and its blocks' f32 scales
            ("xq", samples * HIDDEN // 4 * pair_bytes),
            ("xqs", samples * XQ_BLOCKS * pair_bytes),
            ("sel", samples * MOE_SLOTS * pair_bytes),
            ("prob", samples * MOE_SLOTS * pair_bytes),
            # each (row, slot)'s mid (bf16 pairs; slot 0 the shared expert, whose
            # place here stays empty: its mid is ``mid_sh``), then as FP8 (4 values a
            # word) with its blocks' f32 scales
            ("mid", samples * mid_row(inter, shared_inter) // 2 * pair_bytes),
            ("midq", samples * mid_row(inter, shared_inter) // 4 * pair_bytes),
            ("midqs", samples * mid_row(inter, shared_inter) // ACT_BLOCK * pair_bytes),
            # the shared expert's mid in f32 (a pair a value): its product is
            # quantized without a rounding to bf16
            ("mid_sh", samples * (shared_inter or inter) * pair_bytes),
        ]
        if experts:
            # a row's slots whose expert this rank holds: their count, then the slots
            items += [("local", samples * MOE_SLOTS * pair_bytes)]
    assert len({name for name, _ in items}) == len(items), "mailbox names"
    offset, scratch = 0, {}
    for name, size in items:
        scratch[name] = offset
        offset += _align(size)
    scratch["_bytes"] = offset

    part = npes * samples * HIDDEN * pair_bytes
    region = 2 * part
    # the attention partials, the FFN (MoE or MLP) partials and, with ``x_in``, the
    # layer input's partials: a region each, so no two exchanges of one launch share
    # a word
    names = ("attn", "ffn", "xin") if x_in else ("attn", "ffn")
    symmetric = {name: k * region for k, name in enumerate(names)}
    end = len(names) * region
    symmetric.update(
        {
            "_part_stride": part,
            # the guard's error flags: rank r writes word r of every rank's flags
            "flags": end,
            "_bytes": end + FLAG_BYTES,
        }
    )
    return scratch, symmetric


def stage_tasks(
    samples: int,
    inter: int,
    npes: int = 1,
    kda: bool = False,
    dsa: bool = False,
    dense: bool = False,
    head: bool = False,
    grouped: bool = False,
    experts: int = 0,
    shared_inter: int = 0,
):
    """``(stage name, CTA slots)`` pairs in execution order: a stage's first task runs
    on the CTA after the previous stages' slots."""
    assert not dsa, NO_DSA
    assert not grouped or experts, NO_GROUPED
    shard = FlashShard(npes)
    if head:
        return [("hpost", N_ROW_TILES), ("lmhead", BLOCKS), ("gather", BLOCKS)]
    attention = []
    if kda:
        attention = [
            ("aseam", N_ROW_TILES),
            ("agate", samples),
            # the attention gate's CTAs run none of its tasks
            ("inproj", (shard.kda_in_rows + IN_TILE - 1) // IN_TILE + samples),
            ("fgb", 2 * shard.kda_proj // FGB_TILE),
            ("kda", samples * shard.kda_heads),
            ("oproj", HIDDEN // O_TILE),
        ]
    if dense:
        return attention + [
            ("seam", N_ROW_TILES),
            ("gate", samples),
            ("dug", shard.dense_inter // DUG_TILE),
            ("down", BLOCKS),
        ]
    if experts and grouped:
        # expert-major: the up/gate tasks (a unit's 16 intermediate values) are
        # counted at run time and shared out over every CTA in order; a down task is
        # a 16-row tile of the output for every unit, one a CTA
        return attention + [
            ("seam", N_ROW_TILES),
            ("gate", samples),
            ("router", samples * N_ROUTER),
            ("ug", BLOCKS),
            ("midq", samples * MOE_SLOTS),
            ("down", BLOCKS),
        ]
    if experts:
        n_ug = ep_ug_tasks(samples, inter, shared_inter)
        return attention + [
            ("seam", N_ROW_TILES),
            ("gate", samples),
            ("router", samples * N_ROUTER),
            ("ug", (n_ug + BLOCKS - 1) // BLOCKS * BLOCKS),
            ("midq", samples * MOE_SLOTS),
            ("down", BLOCKS),
        ]
    raise AssertionError(NO_TP_MOE)


# ---------------------------------------------------------------- the LDS budget


def lds_plan(
    samples: int,
    npes: int,
    inter: int,
    kda: bool = False,
    dsa: bool = False,
    dense: bool = False,
    head: bool = False,
    grouped: bool = False,
    verify: int = 1,
    experts: int = 0,
    shared_inter: int = 0,
    marks: int = 0,
) -> dict:
    """The launch's LDS, in f32 words: one array of regions X (every stage's staging
    area in turn, as large as the largest: ``x``, by user), MISC, KEYS, DNW, RED,
    OUT and the expert-major MoE's route table RT. The MoE (``experts``: expert
    parallel) stages one row's FP8 input and one (row, slot)'s FP8 mid at a time;
    with ``grouped`` (expert-major) a unit's rows' FP8 input, and their FP8 mid next
    to the down tile's term of every (row, slot). A timeline build keeps a CTA's
    row of ``marks`` int64 stage marks in an array of its own past that one
    (``mark_bytes``). Raises when the launch does not fit gfx942's 64 KB a
    workgroup."""
    assert not dsa, NO_DSA
    S = samples
    shard = FlashShard(npes)
    moe = not (dense or head)
    assert experts or not moe, NO_TP_MOE
    major = bool(grouped) and moe
    assert not grouped or major, NO_GROUPED
    mix_a = HC_MULT * (1 + HC_MULT)
    x = {
        # a row's mix partials (every seam tile's) and the gate's sums past them
        "gate": N_ROW_TILES * PMIX + 64,
        "seam": S * ROW_TILE * (1 + 2 * HC_MULT) + HC_MULT * N_MIX * (ROW_TILE + 4),
    }
    if head:
        x = {"front": staged_rows(S, HIDDEN) * HIDDEN // 2}
    if kda:
        x["front"] = staged_rows(S, HIDDEN) * HIDDEN // 2
        x["kda_o"] = staged_rows(S, shard.kda_proj) * shard.kda_proj // 2
        # a (row, head) task's vectors, or a verify request's rows'
        x["kda"] = max(S * KDA_DIM, 10 * KDA_DIM, (verify > 1) * verify * 7 * KDA_DIM)
    if dense:
        di = shard.dense_inter
        x["dmid"] = staged_rows(S, di) * di // 2
    misc = [64, S * mix_a]
    if moe:
        mid = max(inter, shared_inter or inter)
        x["router"] = HIDDEN // 2 + 64
        x["xq"] = HIDDEN // 4
        x["down"] = mid // 4
        # the staged row's input scales, or the staged mid's (from word 8)
        misc += [8 + XQ_BLOCKS, 8 + mid // ACT_BLOCK]
    if major:
        cap = ep_unit_rows(S)
        x["xq"] = cap * HIDDEN // 4
        # a unit's rows' FP8 mid, then the tile's term of every (row, slot)
        x["down"] = cap * mid // 4 + S * MOE_SLOTS * (HIDDEN // BLOCKS)
        # a unit's rows' input scales, or their mid's (from word 8)
        misc += [8 + cap * XQ_BLOCKS, 8 + cap * mid // ACT_BLOCK]
    if kda and verify > 1:
        misc += [3 * verify]
    X, MISC = max(x.values()), max(misc)
    KEYS = DNW = S * MOE_SLOTS
    RED = WAVES * 64 * 4
    OUT = max(S * ROW_TILE, S * 2 * UG_TILE)
    RT = ep_route_words(S, experts) if major else 0
    plan = {
        "x": x,
        "X_WORDS": X,
        "MISC_WORDS": MISC,
        "LDS_KEYS": KEYS,
        "DNW_WORDS": DNW,
        "RED_WORDS": RED,
        "OUT_WORDS": OUT,
        "RT_WORDS": RT,
    }
    plan["WORK_WORDS"] = X + MISC + KEYS + DNW + RED + OUT + RT
    plan["work_bytes"] = plan["WORK_WORDS"] * 4
    lds_bytes = plan["work_bytes"]
    if marks:
        # the marks' array starts on a 16-byte boundary of its own
        plan["mark_bytes"] = marks * 8
        lds_bytes = _align(lds_bytes, 16) + plan["mark_bytes"]
    if lds_bytes > LDS_BYTES:
        top = max(x, key=x.get)
        raise AssertionError(
            f"gfx942: this launch needs {lds_bytes} bytes of LDS a workgroup, "
            f"the target has {LDS_BYTES} (largest staging area: {top}, "
            f"{x[top] * 4} bytes)"
        )
    return plan


def check_descriptor(kd: bytes, what: str = "this launch") -> dict:
    """The budget of a compiled launch, from its 64-byte AMDHSA kernel descriptor
    (the ``<kernel>.kd`` symbol of the code object): LDS within 64 KB, at most
    ``REGISTERS`` vector registers and accumulators together, no stack (a spill).
    Raises when it does not hold; returns the numbers."""
    lds, stack = struct.unpack_from("<II", kd, 0)
    rsrc3, rsrc1 = struct.unpack_from("<II", kd, 44)
    # gfx90a and later: registers in granules of 8, accumulators counted in
    regs = ((rsrc1 & 63) + 1) * 8
    accum_offset = ((rsrc3 & 63) + 1) * 4
    got = dict(lds_bytes=lds, registers=regs, accum_offset=accum_offset, stack=stack)
    if lds > LDS_BYTES or regs > REGISTERS or stack:
        raise AssertionError(
            f"gfx942: {what} is not resident on 256 compute units: {lds} bytes of "
            f"LDS (at most {LDS_BYTES}), {regs} vector registers and accumulators "
            f"(at most {REGISTERS}), {stack} bytes of stack (0)"
        )
    return got
