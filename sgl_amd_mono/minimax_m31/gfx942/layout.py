# SPDX-License-Identifier: Apache-2.0
"""Compile-time layout of MiniMax-M3.1-Flash's layer launch on gfx942 (MI300X): the
model's shapes at TP4, the grid, where each stage's tasks run, the scratch and peer
regions, the LDS, and the launch's budget on the target.

Plain Python: nothing here traces a kernel, so the host code and the CPU tests read
the same numbers the kernel is built from.

The budget (``check_descriptor``). A launch is a grid of workgroups that wait on each
other, so all of them must be resident at once, one a compute unit: at most 64 KB of
LDS, at most 256 vector registers and accumulators together (8 waves on a compute
unit's 4 SIMDs, two waves a SIMD whose register file holds 512), and no stack. LLVM
only prints when the LDS is past the limit, so the build checks the compiled code.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from sgl_amd_mono.common.plan import THREADS, WAVES, pair_layout

# ---------------------------------------------------------------- the model at TP4
HIDDEN = 6144
INTER = 768  # a TP4 rank's expert intermediate
EXPERTS = 128
TOPK = 4
ROUTED_SCALE = 2.0
EPS = 1e-6
ALPHA, LIMIT = 1.702, 7.0  # SwiGLU-OAI
ATTN_K = 2048  # a TP4 rank's o_proj input: 16 heads of 128

# rows a launch is built for: 1 to 4 requests of a DSpark verify step, 8 rows each
WIDTHS = (8, 16, 24, 32)
MAX_ROWS = max(WIDTHS)

# ---------------------------------------------------------------- the target
LDS_BYTES = 64 << 10
REGISTERS = 256
# The launch's workgroups: an MI300X's compute units, a CTA each. A compute unit reads
# cold weights and decodes them at its own rate whatever its waves, so a stage's time
# goes with the units at work.
GRID = 304


def first_task(bid, base, grid):
    """CTA ``bid``'s first task of a stage placed from CTA ``base`` of a ``grid``."""
    return (bid - base % grid + grid) % grid


# ---------------------------------------------------------------- task shapes
COLS = 32  # columns of a seam, combine or final task
ROW_LANES = COLS // 2  # a row's bf16 pairs of such a task: one 16-lane group
SEAM_TASKS = HIDDEN // COLS  # 192, each a part of a row's sum of squares
assert MAX_ROWS * ROW_LANES <= THREADS and SEAM_TASKS <= GRID

# the router, 16 experts a tile, its sum cut as hipBLASLt cuts SGLang's torch.mm on an
# MI300X (``stages/router.py``): K in segments, a segment's chains taking turns of
# ``ROUTER_DEPTH`` K
ROUTER_TILE = 16
ROUTER_PARTS = 4  # segments: the library's GlobalSplitU on this card
ROUTER_K = HIDDEN // ROUTER_PARTS
ROUTER_CHAINS = 4  # a segment's chains, a wave each: its LocalSplitU
ROUTER_DEPTH = 512  # its DepthU
ROUTER_TILES = EXPERTS // ROUTER_TILE
assert ROUTER_K % ROUTER_DEPTH == 0 and ROUTER_DEPTH % (ROUTER_CHAINS * 32) == 0
# a chain a SIMD: a compute unit's waves w and w + WAVES / 2 share one
assert ROUTER_CHAINS <= WAVES // 2


def router_tasks(s: int) -> int:
    """(16 experts, K segment, 16 rows) tiles."""
    return ROUTER_TILES * ROUTER_PARTS * -(-s // 16)


# the shared expert (``stages.mlp``): a gate tile and its up tile a task
SHARED_INTER = 768  # a TP4 rank's shared expert intermediate
DENSE_INTER = 3072  # a TP4 rank's dense MLP intermediate (layers 0 to 2)
SHARED_UP_TASKS = SHARED_INTER // 16
# its tasks' first CTA: past the CTAs the widest step's router tasks wrap onto
SHARED_UP_BASE = 64
assert SEAM_TASKS + MAX_ROWS + router_tasks(MAX_ROWS) - GRID <= SHARED_UP_BASE


# the routed experts: a slot is an expert and up to 8 of the rows routed to it. A
# tile is 16 of the expert's weight rows times the slot's rows, a chain of MFMAs
# over all K (``stages/experts.py``). A CTA's LDS holds X of ``NARROW_COLS`` rows:
# every K of a slot of that many rows, half the K at a time of a wider one's
SLOT_COLS = 8
NARROW_COLS = 4
SLOT_SPLIT = MAX_ROWS // SLOT_COLS  # slots of one expert at most
# What a slot's tasks cost, in arbitrary units, with up to ``NARROW_COLS`` rows and
# with more: its share of the grid's CTAs. A tile costs the same whatever its rows.
SLOT_COST = (1, 1)
TILE = 16  # weight rows of a tile
UP_TASKS = INTER // TILE  # 48 a slot: a gate tile and its up tile, 16 of MID
UP_BLOCKS = HIDDEN // 128  # 128-K blocks of a gate / up chain: a weight load each
DOWN_ROWS = 32  # output rows of a down task: two tiles
DOWN_TASKS = HIDDEN // DOWN_ROWS  # 192 a slot
DOWN_BLOCKS = INTER // 128  # 128-K blocks of a down chain
# A row of X in a CTA's LDS, 4-byte words: its bf16 pairs and a skew that puts the
# slot's rows on other LDS banks. The rows of a wide slot are half as long
X_ROW_WORDS = HIDDEN // 2 + 16
X_LDS_WORDS = NARROW_COLS * X_ROW_WORDS
assert X_LDS_WORDS % SLOT_COLS == 0 and X_LDS_WORDS // SLOT_COLS >= HIDDEN // 4


def max_slots(s: int) -> int:
    """Routed slots of a step at most: a slot a pick."""
    return min(EXPERTS, TOPK * s)


# What a CTA can take of the routed experts' tasks, in arbitrary units: any CTA, and
# one that ran a shared-expert up task first. Such a CTA starts the experts late, by
# a few percent of the up tasks' time on MI300X and more at wider steps: the second
# number takes that off. ``CTA_CAPACITY`` shares the CTAs among the slots,
# ``UP_SHARE`` a slot's up tasks among its CTAs; its down tasks, which start
# together, are shared evenly.
CTA_CAPACITY = (20, 19)
UP_SHARE = (16, 15)
EVEN_SHARE = (1, 1)


# ---------------------------------------------------------------- the launch's key
@dataclass(frozen=True)
class LayerBuild:
    """One launch at one width; every field is a scalar of the JIT cache key.

    ``oproj``, ``shared``: where the o_proj partial and the shared expert's output
    come from: ``"stage"`` (the launch computes them) or ``"in"`` (an argument holds
    them: the stage tests' inlet). ``shared`` may be ``"none"``.
    """

    rows: int
    tp: int = 4
    grid: int = GRID
    oproj: str = "in"
    shared: str = "in"
    # the dense MLP of layers 0 to 2 in the shared expert's stages, in place of the MoE
    dense: bool = False
    router: bool = False
    routed: bool = False
    timeline: bool = False
    # False: a failed wait keeps the launch running and leaves its error words (tests)
    stop: bool = True
    # fault injection: this CTA never marks the epoch barrier
    drop_mark: int = -1
    # SGLANG_AMD_MONO_FAULT_INJECT (``guard.fault_injection``): the wait that stalls
    fault_site: int = 0
    fault_after: int = 0

    def __post_init__(self):
        assert self.rows in WIDTHS, f"rows {self.rows}: built for {WIDTHS}"
        # CTA 0's threads wait for a CTA's epoch mark each; a routed slot has a CTA
        assert SEAM_TASKS <= self.grid <= THREADS, f"a grid of {self.grid} CTAs"
        need = max_slots(self.rows) * max(SLOT_COST) * max(CTA_CAPACITY)
        assert need <= capacity(self, self.grid) * min(SLOT_COST)
        assert self.oproj in ("in", "stage") and self.shared in ("none", "in", "stage")
        assert self.router or not self.routed, "the routed experts need the router"
        assert not self.dense or (self.shared == "stage" and not self.router), (
            "the dense MLP runs in the shared expert's stages, without a router"
        )


def capacity(key: LayerBuild, b, units=CTA_CAPACITY):
    """The capacity of the CTAs before CTA ``b`` (an int), in ``units``: (any CTA's,
    that of one with a shared-expert up task)."""
    full, busy = units
    if key.shared != "stage":
        return full * b
    return full * b - (full - busy) * min(max(b - SHARED_UP_BASE, 0), SHARED_UP_TASKS)


def mlp_inter(key: LayerBuild) -> int:
    """The intermediate width of the MLP the shared expert's stages run."""
    return DENSE_INTER if key.dense else SHARED_INTER


def mlp_up_tasks(key: LayerBuild) -> int:
    """Its gate_up tasks: a gate tile and its up tile a task."""
    return mlp_inter(key) // 16


def kernel_name(key: LayerBuild) -> str:
    name = f"minimax_m31_gfx942_ffn_s{key.rows}_tp{key.tp}"
    if key.grid != GRID:
        name += f"_g{key.grid}"
    name += f"_o{key.oproj}_h{key.shared}"
    if key.dense:
        name += "_dense"
    if key.router:
        name += "_r"
    if key.routed:
        name += "_x"
    if key.timeline:
        name += "_tl"
    if not key.stop:
        name += "_nostop"
    if key.drop_mark >= 0:
        name += f"_drop{key.drop_mark}"
    if key.fault_site:
        name += f"_fault{key.fault_site}_{key.fault_after}"
    return name


# ---------------------------------------------------------------- stage placement
def stage_order(key: LayerBuild) -> list[tuple[str, int]]:
    """``(stage, tasks)`` in execution order. Task ``t`` of a stage runs on CTA
    ``(base + t) % key.grid`` (``stage_bases``); every CTA walks the stages in order."""
    s = key.rows
    order = [("push", SEAM_TASKS), ("reduce", SEAM_TASKS), ("norm", s)]
    if key.shared == "stage":
        # a dense layer's rows are quantized in their norm tasks
        order += [] if key.dense else [("quant", s)]
        order += [("sup", mlp_up_tasks(key))]
    if key.router:
        order += [("router", router_tasks(s)), ("route", s)]
    order += [("combine", SEAM_TASKS), ("final", SEAM_TASKS)]
    return order


def stage_bases(key: LayerBuild) -> dict[str, int]:
    """Each stage's first CTA. The seam's two stages share their CTAs (a CTA pushes
    its columns, then reduces them), and so do the combine and the final; the rows'
    norm and route tasks follow the seam's CTAs, the router's the norm's. A row's
    CTA quantizes it for the shared expert right after its norm."""
    s = key.rows
    bases = {"push": 0, "reduce": 0, "norm": SEAM_TASKS, "route": SEAM_TASKS}
    # the dense MLP's gate_up has a task a seam CTA: each runs its own after its
    # seam tasks
    bases["quant"], bases["sup"] = SEAM_TASKS, 0 if key.dense else SHARED_UP_BASE
    bases["router"] = (SEAM_TASKS + s) % key.grid
    bases["combine"] = bases["final"] = 0
    return {name: bases[name] for name, _ in stage_order(key)}


# ---------------------------------------------------------------- scratch
TL_STAGES = (
    "push",
    "reduce",
    "norm",
    "quant",
    "sup",
    "router",
    "route",
    "table",
    "up_fill",
    "up_tasks",
    "up",
    "down_wait",
    "down_fill",
    "down",
    "combine",
    "final",
    "epoch",
)
TL_POINTS = 1 + len(TL_STAGES)


def scratch_layout(key: LayerBuild) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of the launch's scratch: the tagged pairs, then
    the data they announce.

    arf    [row][seam task]       the task's columns of AR are stored
    xrdy   [row]                  XN of the row is stored
    xqf    [row]                  XQ and XS of the row are stored
    smidf  [shared up task]       the task's columns of SMID are stored
    logit  [row][expert][segment] a K segment of the router's logit
    route  [row][2 TOPK]          the picked experts, then their weights
    upf    [CTA]                  the CTA's up tasks' MID is stored
    dnf    [slot][down task]      the task's Y of the slot's picks is stored
    ar     bf16 [row][HIDDEN]     the ranks' o_proj partials, summed
    xn     bf16 [row][HIDDEN]     the normed row
    xq     fp8 [row][HIDDEN]      the same, quantized as the FP8 linears read it
    xs     f32 [row][HIDDEN / 128]  its block scales
    smid   bf16 [row][SHARED_INTER]  the shared expert's SwiGLU output
    logits f32 [row][expert]      the router's logits, as the route ranks them (for
                                  the host: no stage reads them)
    mid    bf16 [pick][INTER]     a pick's SwiGLU output, every 32 K as a down
                                  chain's lane groups read them: for g = 0 .. 3
                                  K ``8 (g / 2) + g % 2 + {0 2 4 6}``, then those
                                  16 later (a pick is ``TOPK row + rank``)
    y      f32 [pick][HIDDEN]     a pick's down product times its route weight
    tl     i64 [CTA][TL_POINTS]   the timeline's stamps
    """
    s = key.rows
    tagged = [("arf", s * SEAM_TASKS), ("xrdy", s)]
    if key.shared == "stage":
        tagged += [("xqf", s), ("smidf", mlp_up_tasks(key))]
    if key.router:
        tagged += [("logit", s * EXPERTS * ROUTER_PARTS), ("route", s * 2 * TOPK)]
    if key.routed:
        tagged += [("upf", key.grid), ("dnf", max_slots(s) * DOWN_TASKS)]
    out = pair_layout(tagged, align=256)
    off = -(-max(o + n for o, n in out.values()) // 256) * 256
    data = [("ar", s * HIDDEN * 2), ("xn", s * HIDDEN * 2)]
    if key.shared == "stage":
        data += [("xq", s * HIDDEN), ("xs", s * (HIDDEN // 128) * 4)]
        data += [("smid", s * mlp_inter(key) * 2)]
    if key.router:
        data += [("logits", s * EXPERTS * 4)]
    if key.routed:
        data += [("mid", TOPK * s * INTER * 2), ("y", TOPK * s * HIDDEN * 4)]
    if key.timeline:
        data += [("tl", key.grid * TL_POINTS * 8)]
    for name, nbytes in data:
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(key: LayerBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


# ---------------------------------------------------------------- peer memory
def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions, sized for ``MAX_ROWS``: every rank's attention
    partials, then every rank's MoE partials, a tagged pair a bf16 pair."""
    return 2 * tp * MAX_ROWS * (HIDDEN // 2) * 8


def flags_offset(tp: int) -> int:
    """The guard's peer flags, past the two parity halves; the same at every width."""
    return 2 * peer_half_bytes(tp)


def peer_bytes(tp: int) -> int:
    from sgl_amd_mono.common.guard import FLAG_BYTES

    return flags_offset(tp) + FLAG_BYTES


def attn_pair(key: LayerBuild, src, t, pair):
    """The pair of rank ``src``'s attention partial of (row, bf16 pair) in a half."""
    return (src * key.rows + t) * (HIDDEN // 2) + pair


def ffn_pair(key: LayerBuild, src, t, pair):
    """Likewise of its MoE partial."""
    return (key.tp * key.rows + src * key.rows + t) * (HIDDEN // 2) + pair


# ---------------------------------------------------------------- LDS
# A workgroup's LDS is what the launch keeps across its stages (KEEP: the route
# table) and a pool every stage uses in turn, as large as the largest stage's need.
KEEP_BYTES = 8 << 10
STAGE_BYTES = 56 << 10
# the router's chains' MFMA accumulators: 4 f32 a lane
RED_WORDS = ROUTER_CHAINS * 64 * 4


def table_layout(key: LayerBuild) -> dict[str, int]:
    """First int32 word of each part of the route table every CTA keeps in LDS from
    the table stage on, and ``_words``:

    pick_e [row][rank]  the row's picked experts in rank order (a padded row's: -1)
    pick_w [row][rank]  their route weights, f32 bits
    mask   [expert]     the rows that pick the expert, a bit a row
    eslot  [expert]     its first slot
    slot   [slot]       ``expert | first << 8``: a slot is an expert and up to
                        ``SLOT_COLS`` of its rows in row order, from its
                        ``first``-th; slots are in expert order
    pslot  [row][rank]  the pick's slot
    misc   [0]          the slots; [1] the slots of experts 0 .. 63; [2], [3] the
                        slots 0 .. 63 and 64 .. of more than ``NARROW_COLS`` rows; [4] the
                        slot of this CTA's tasks, [5], [6] the cost of the slots
                        before it and with it, [7] of all the slots (``SLOT_COST``)
    wave   [wave]       the ``wave_sync`` counter of the wave's down tasks
    scale  [code][4]    the byte tables of every MXFP4 scale code (``mxfp4.tables``)
    """
    s = key.rows
    out, off = {}, 0
    for name, words in (
        ("pick_e", TOPK * s),
        ("pick_w", TOPK * s),
        ("mask", EXPERTS),
        ("eslot", EXPERTS),
        ("slot", max_slots(s)),
        ("pslot", TOPK * s),
        ("misc", 8),
        ("wave", WAVES),
        ("scale", 4 * 256),
    ):
        out[name] = off
        off += words
    out["_words"] = off
    return out


def keep_words(key: LayerBuild) -> int:
    """4-byte words of LDS the launch keeps across its stages."""
    return table_layout(key)["_words"] if key.routed else 16


def lds_plan(key: LayerBuild, stages: dict[str, int]) -> dict:
    """The launch's LDS: ``keep`` and ``pool`` in 4-byte words, and ``bytes``.
    ``stages``: the words each built stage needs while it runs. Raises when a stage
    or the whole is past its share of the target's LDS."""
    plan = {"keep": keep_words(key), "pool": max(stages.values()), "stages": stages}
    plan["bytes"] = 4 * (plan["keep"] + plan["pool"])
    name = kernel_name(key)
    assert 4 * plan["keep"] <= KEEP_BYTES, f"{name}: keeps {4 * plan['keep']} B of LDS"
    for stage, words in stages.items():
        assert 4 * words <= STAGE_BYTES, (
            f"gfx942: {name}'s stage {stage} needs {4 * words} bytes of LDS, a "
            f"stage has {STAGE_BYTES}"
        )
    assert plan["bytes"] <= LDS_BYTES
    return plan


# ---------------------------------------------------------------- the budget
def check_descriptor(kd: bytes, what: str = "this launch") -> dict:
    """The budget of a compiled launch, from its 64-byte AMDHSA kernel descriptor (the
    ``<kernel>.kd`` symbol of the code object): LDS within 64 KB, at most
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
            f"gfx942: {what} is not resident, a CTA a compute unit: {lds} bytes "
            f"of LDS (at most {LDS_BYTES}), {regs} vector registers and accumulators "
            f"(at most {REGISTERS}), {stack} bytes of stack (0)"
        )
    return got
