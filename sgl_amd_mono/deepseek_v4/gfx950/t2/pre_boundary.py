# SPDX-License-Identifier: Apache-2.0
"""t2 (two requests a step, 14 rows) phase groups: the mHC boundary A at the start of a layer -- alone (the stage launch's ``mhc_boundary``,
``stages/mhc_boundary_kernel.build_mhc``) or with the previous layer's FFN sum over the 8 ranks in front of it
(``groups`` describes that form; no launch of this template has it).

The stage launch's build already keeps its stages at module level (``stage_slice_v2`` / ``stage_row``); the
closure part was only the launch shell (``_kmhc_body``: the context, the form-C epoch read) and the role
dispatch with the epoch's arrival (``run_mhc``). Here the dispatch is ``mhc_body(c, u)`` without the arrival (a
layer launch has one epoch and one arrival of its own).

Group contract (layer launch):
  - ``n_cta`` = NB + S = 224 + S (238 at 14 rows); ``resident``: at 14 rows the boundary is built with ``rd``
    (``mhc_opts``): each row task sums its row's records of the 224 slices itself, polling the slices' pairs in the
    mailbox (the two-level reduction ``red2``, where the slices' waves also poll the other slices' partials, is the
    build below 14 rows): the 238 tasks must run at the same time, one a CTA.
  - task u < 224 = slice u (columns 32 u .. 32 u + 31), u >= 224 = row u - 224.
  - ``c["tag"]`` = (ep << 1) | 1 from the layer's epoch, ``c["mbox"]`` the group's mailbox.
  - the ``_ar`` variant also waits on the 7 other ranks (system scope; the guard carries the peers' flags).
"""

from dataclasses import dataclass

import flydsl.expr as fx

from sgl_amd_mono.common.ops import CM_DEV
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.deepseek_v4.gfx950.stages import mhc_boundary_kernel as KM

traced = KM.traced
SOURCES = kernel_sources(__name__)


@traced
def mhc_body(c, u):
    """The stage launch's ``run_mhc`` (ROLE_BOTH) without the epoch's arrival: slice u, or row u - NB."""
    NB = c["NB"]
    sl = c["slice_fn"]
    if u < NB:
        sl(c, u)
    else:
        c["row_fn"](c, u - NB)


def mhc_opts(S: int, opts=None) -> dict:
    """The options the stage launch's glue builds the boundary with (``MhcBoundary.__init__``)."""
    opts = dict(opts or {})
    if "rd" not in opts and not int(opts.get("dist", 0)) and S >= 14:
        opts["rd"] = 1
    opts.pop("two", None)
    return opts


def mhc_ctx(S, opts, lds, tid, bid, ep, args, stamps, mbox, epoch):
    """The stage context the stage launch's ``_kmhc_body`` builds (``bid`` = the task index; ``ep`` = the launch epoch)."""
    NB = KM.slices_of(opts)
    NT = (S + 15) // 16
    dist = int(opts.get("dist", 0))
    slice_fn = (
        KM.stage_slice_v3
        if dist
        else (KM.stage_slice_v2 if KM.cols_of(opts) == 32 else KM.stage_slice)
    )
    row_fn = KM.stage_row_v3 if dist else KM.stage_row
    return {
        "S": S,
        "NB": NB,
        "NT": NT,
        "COLS": KM.cols_of(opts),
        "slice_fn": slice_fn,
        "row_fn": row_fn,
        "sb": int(opts.get("sb", 0)),
        "sep": int(opts.get("sep", 0)),
        "pk": int(opts.get("pk", 1))
        and (KM.red2_of(opts) or int(opts.get("rd", 0)))
        and not int(opts.get("dist", 0)),
        "rd": int(opts.get("rd", 0)) and not int(opts.get("dist", 0)),
        "es": int(opts.get("es", 1))
        and KM.red2_of(opts)
        and not int(opts.get("dist", 0))
        and KM.LT_OPT(opts),
        "pb": int(opts.get("pb", 0)),
        "lr": int(opts.get("lr", 0)),
        "W": KM.rec_width(opts),
        "red2": KM.red2_of(opts),
        "lg": KM.lg_of(opts),
        "lgq": int(opts.get("lgq", 1)),
        "gl": lds.gl.ptr,
        "gpart": lds.gpart.ptr,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "gsum": lds.gsum.ptr,
        "msum": lds.msum.ptr,
        "misc": lds.misc.ptr,
        "tag": (ep << 1) | 1,
        "ep": ep,
        "cta": bid,
        "NCTA_ALL": NB + S,
        "prof": int(opts.get("prof", 0)),
        "stamps": stamps,
        "mbox": mbox,
        "epoch": epoch,
        "args": args,
    }


def mhc_lds_words(S, opts):
    """(name, f32 / i32 words) of the stage launch's boundary LDS struct, in order."""
    NT = (S + 15) // 16
    return (
        ("red", NT * (2 if KM.cols_of(opts) == 128 else 1) * KM.WAVES * 64 * 4),
        ("gsum", KM.WAVES * 16),
        ("msum", KM.WAVES * 40),
        ("gpart", NT * 8 * 16 * 12),
        ("gl", 4 * 32 * 5 + 4),
        ("misc", 64),
        ("ep", 4),
    )


def lds_bytes(words):
    n = 0
    for _name, w in words:
        n = -(-n // 16) * 16 + 4 * w
    return n


@dataclass(frozen=True)
class MhcGroup:
    name: str
    n_cta: int
    lds_bytes: int
    resident: bool
    needs: tuple
    gives: tuple
    peers: bool


def groups(S=7, opts=None):
    opts = mhc_opts(S, opts)
    NB = KM.slices_of(opts)
    return (
        MhcGroup(
            "mhc_a",
            NB + S,
            lds_bytes(mhc_lds_words(S, opts)),
            True,
            ("in.hidden_states", "in.prev_residual", "in.prev_post", "in.prev_comb"),
            ("A.residual", "A.x", "A.post", "A.comb"),
            False,
        ),
        MhcGroup(
            "mhc_ar_a",
            NB + S,
            None,
            True,
            (
                "ffn.partial (this rank)",
                "in.prev_residual",
                "in.prev_post",
                "in.prev_comb",
            ),
            ("A.residual", "A.x", "A.post", "A.comb", "ffn.sum"),
            True,
        ),
    )


# ---------------------------------------------------------------- one group alone = the stage launch's launch


# ---------------------------------------------------------------- the group of a layer launch
try:  # the assembler's runtime (the layer launch's groups below need it)
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_runtime as LR  # noqa: F401
except ImportError:  # the single-launch builds above do not need it
    LR = None

from aiter.ops.flydsl.kernels import buffer_ops as _bo  # noqa: E402

from sgl_amd_mono.common.ops import rsrc as _rsrc  # noqa: E402


def _st_dev(addr, off, v, cm=0):
    """``KM.st`` with device scope (``CM_DEV``) where the call gave the default policy: the boundary's outputs
    (A.x, A.residual, A.post, A.comb) are read by later groups of the same launch."""
    _bo.buffer_store(v, _rsrc(addr), off, cache_modifier=cm if cm else CM_DEV)


def swap_st(fn):
    """Trace time: point the boundary module's store helper at ``fn``; returns the previous one."""
    prev = KM.st
    KM.st = fn
    return prev


BNDA_ARGS = (
    "x",
    "res_in",
    "post_in",
    "comb_in",
    "fn",
    "scale",
    "base",
    "norm_w",
    "res_out",
    "x_out",
    "post_out",
    "comb_out",
)


@traced
def bnda_body(c, u):
    """Group ``bnda`` (order bndA): the stage launch's boundary (``mhc_body``) on task u, the layer's epoch / tag, its
    outputs stored at device scope (the only change against the stage launch's code: the cache policy of 4 stores)."""
    S = c["S"]
    opts = mhc_opts(S)
    a = c["a"]
    ctx = mhc_ctx(
        S,
        opts,
        c["lds"],
        c["tid"],
        u,
        c["ep"],
        local_args("bnda", a, BNDA_ARGS),
        0,
        LR.buf(c, "bnda_mb"),
        0,
    )
    prev = swap_st(_st_dev)
    mhc_body(ctx, u)
    swap_st(prev)


def bnda_lds(S=7, opts=None):
    """The group's LDS struct (the stage launch's boundary ``Lds``)."""
    opts = mhc_opts(S, opts)
    NT = (S + 15) // 16

    @fx.struct
    class BndaLds:
        red: fx.Array[
            fx.Float32,
            NT * (2 if KM.cols_of(opts) == 128 else 1) * KM.WAVES * 64 * 4,
            16,
        ]
        gsum: fx.Array[fx.Float32, KM.WAVES * 16, 16]
        msum: fx.Array[fx.Float32, KM.WAVES * 40, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        ep: fx.Array[fx.Int32, 4, 16]

    return BndaLds


def bnda_group(key):
    """``bnda``: the boundary A alone. NB + S tasks (224 slices + S rows: 238 at 14 rows), resident (the rows poll the
    slices' records in the group's mailbox); no needs (its inputs come from the previous launch)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_plan as LA

    S = key.batch * key.tokens
    opts = mhc_opts(S)
    NB = KM.slices_of(opts)
    readers_x = ("fronta", "comp", "compp")
    return LA.Group(
        name="bnda",
        order=LA.SEG["bndA"],
        n_cta=NB + S,
        lds=bnda_lds(S),
        args=decl_args("bnda", BNDA_ARGS),
        body=bnda_body,
        needs=(),
        gives=(
            LA.Give("bnda_mb", "mbox", nbytes=KM.mbox_pairs(S, NB, opts) * 8),
            LA.Give("A.x", "buffer", nbytes=0, arg="x_out", readers=readers_x),
            LA.Give("A.residual", "buffer", nbytes=0, arg="res_out", readers=("wob",)),
            LA.Give("A.post", "buffer", nbytes=0, arg="post_out", readers=("wob",)),
            LA.Give("A.comb", "buffer", nbytes=0, arg="comb_out", readers=("wob",)),
        ),
        resident=True,
    )


def bnda_rows(key):
    """The tasks of ``bnda`` that write A.x (the row tasks NB .. NB + S - 1): a ``Need`` range."""
    S = key.batch * key.tokens
    NB = KM.slices_of(mhc_opts(S))
    return lambda u: (NB, NB + S)


def register():
    """Register the boundary A with the assembler (``span_plan.register``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import pre_binders

    pre_binders.register_binders()
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_plan as LA

    LA.register(LA.SEG["bndA"], LA.SEG["bndA"], lambda key: [bnda_group(key)])


# ---------------------------------------------------------------- arguments shared between pre's groups
# One kernel parameter for a tensor several groups read or write (``Arg(shared=True)``): fewer kernel argument
# bytes (a CSA layer@1 went past the assembler's 1,024 B) and fewer SGPRs. Group -> {its local name: the shared name}.
SHARED = {
    # A.residual / A.post / A.comb under post's shared names (its wob reads them in a layer launch)
    "bnda": {
        "x_out": "ax",
        "res_out": "ares",
        "post_out": "apost",
        "comb_out": "acomb",
    },
    "fronta": {"x": "ax", "qkv": "qkv_a"},
    "frontb": {
        "qkv": "qkv_a",
        "pos": "positions",
        "cos": "rope_cos",
        "sin": "rope_sin",
        "q_out": "q_out",
        "q_rope": "q_rope",
        "kv_pool": "kv_pool",
        "kv_rope": "kv_rope_pool",
        "idxq": "idxq",
    },
    "compp": {"x": "ax"},
    "compt": {
        "iq": "idxq",
        "qpos": "positions",
        "qcos": "rope_cos",
        "qsin": "rope_sin",
        "q4o": "qfp4",
        "qso": "qscale",
        "o2": "idxw",
        "ukv": "kv_pool",
        "ukvr": "kv_rope_pool",
        "ikv": "ik_payload",
        "iks": "ik_scale",
    },
}


def in_launch(c, name):
    """Trace time: whether group ``name`` runs in this launch (the assembler's runtime lists the launch's groups in
    ``c["rt"]["n"]``; a group built alone, or a runtime without the list: True, so the wait stays)."""
    rt = c.get("rt") or {}
    if rt.get("alone") or "n" not in rt:
        return True
    return name in rt["n"]


def fit(gs):
    """(Kept for its callers.) ``Need(optional=True)`` does this now: pre's needs on
    boundary A and on the compressor (compT / comp) are optional, the plan drops the ones whose source is not in the
    span and the bodies' waits on them are no-ops. Returns the list unchanged."""
    return list(gs)


def decl_args(group, names, i32=()):
    """K1 ``Arg``s of ``group`` for its local ``names`` (shared ones under their shared name)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_plan as LA

    sh = SHARED.get(group, {})
    out = []
    for n in names:
        ty = "i32" if n in i32 else "ptr"
        out.append(LA.Arg(sh[n], ty, shared=True) if n in sh else LA.Arg(n, ty))
    return tuple(out)


def local_args(group, a, names):
    """The group's arguments by local name from the runtime's ``c["a"]`` (shared ones looked up by shared name;
    a name the group did not declare -> absent)."""
    sh = SHARED.get(group, {})
    out = {}
    for n in names:
        k = sh.get(n, n)
        if k in a:
            out[n] = a[k]
    return out
