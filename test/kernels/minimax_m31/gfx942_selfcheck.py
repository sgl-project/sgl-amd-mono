# SPDX-License-Identifier: Apache-2.0
"""The check of ``check_gfx942.py``, on one card:

    python test/kernels/minimax_m31/gfx942_selfcheck.py [--only NAME,...] [--part I/N]
        [--log DIR]

Two kinds of run, all in this process. ``pass``: SGLang's own op as the candidate must
pass every check of its segment. ``reject``: a candidate wrong on purpose
(``gfx942_negatives``), or SGLang's op where it does not hold a rule itself, must be
caught by the record named for it, on content, with no run failing on a shape or an
exception. A third, ``fail``, is a run that must not pass at all (it compares
nothing). The exit code is 0 when every run did what it must.

``--log DIR`` keeps each run's full output there; the lines of failed records and
each run's verdict are printed here. ``--part I/N`` runs every N-th run from the I-th
on: the whole list in N pieces, each short enough for a shared card.
"""

import argparse
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_gfx942 as K  # noqa: E402
import gfx942_stock as S  # noqa: E402

WITH_PAD = "compare,twice,rows,graph,pad"

# (name, must, arguments of check_gfx942)
RUNS = [
    # SGLang's own op as the candidate: every check of the segment
    *[
        (f"ref {name}", "pass", ["--segment", f"linear:{name}", "--candidate", "ref"])
        for name in S.FP8_LINEARS
    ],
    (
        "ref norm",
        "pass",
        ["--segment", "norm", "--candidate", "ref", "--checks", WITH_PAD],
    ),
    ("ref norm0", "pass", ["--segment", "norm0", "--candidate", "ref"]),
    # SGLang's producer writes a padding row's K and V into the padding slot
    (
        "ref front",
        "pass",
        [
            "--segment",
            "front",
            "--candidate",
            "ref",
            "--checks",
            WITH_PAD,
            "--contexts",
            "edge,380000",
        ],
    ),
    (
        "ref attn_front",
        "pass",
        ["--segment", "attn_front", "--candidate", "ref", "--contexts", "edge,380000"],
    ),
    ("ref attn_front0", "pass", ["--segment", "attn_front0", "--candidate", "ref"]),
    (
        "ref select",
        "pass",
        [
            "--segment",
            "select",
            "--candidate",
            "ref",
            "--contexts",
            "edge,30000",
            "--checks",
            WITH_PAD,
        ],
    ),
    (
        "ref select grouped",
        "pass",
        [
            "--segment",
            "select",
            "--candidate",
            "ref",
            "--grouped",
            "1",
            "--contexts",
            "edge,30000",
        ],
    ),
    # SGLang's attention is not row independent across 16 -> 24 rows: its segments' rows check
    # is within a split count by default (8 against 16 rows, 24 against 32)
    (
        "ref sparse",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--contexts",
            "edge,30000",
        ],
    ),
    # the composites that end in SGLang's attention share its row dependence, and the default
    (
        "ref attn_core",
        "pass",
        [
            "--segment",
            "attn_core",
            "--candidate",
            "ref",
            "--contexts",
            "edge,30000",
        ],
    ),
    (
        "ref attn_half",
        "pass",
        [
            "--segment",
            "attn_half",
            "--candidate",
            "ref",
            "--contexts",
            "edge,30000",
        ],
    ),
    (
        "ref attn_half0",
        "pass",
        [
            "--segment",
            "attn_half0",
            "--candidate",
            "ref",
        ],
    ),
    (
        "ref window",
        "pass",
        ["--segment", "window", "--candidate", "ref", "--checks", WITH_PAD],
    ),
    ("ref router", "pass", ["--segment", "router", "--candidate", "ref"]),
    ("ref swiglu shared", "pass", ["--segment", "swiglu:shared", "--candidate", "ref"]),
    ("ref swiglu dense", "pass", ["--segment", "swiglu:dense", "--candidate", "ref"]),
    ("ref mlp shared", "pass", ["--segment", "mlp:shared", "--candidate", "ref"]),
    ("ref mlp dense", "pass", ["--segment", "mlp:dense", "--candidate", "ref"]),
    ("ref experts", "pass", ["--segment", "experts", "--candidate", "ref"]),
    (
        "ref draft_kv",
        "pass",
        [
            "--segment",
            "draft_kv",
            "--candidate",
            "ref",
            "--contexts",
            "edge,100000",
            "--checks",
            WITH_PAD + ",padwrite",
        ],
    ),
    # candidates that must be caught
    (
        "order, bytes",
        "reject",
        [
            "--segment",
            "linear:o_proj",
            "--candidate",
            "neg:order",
            "--kinds",
            "cancel",
            "--checks",
            "compare",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "order, qkv_idx",
        "reject",
        [
            "--segment",
            "linear:qkv_idx",
            "--candidate",
            "neg:order",
            "--kinds",
            "cancel",
            "--checks",
            "compare",
            "--expect-reject",
            "compare|",
        ],
    ),
    # the same candidate under a bound: why a stage declared bitwise is never compared by one
    (
        "order, under a bound",
        "pass",
        [
            "--segment",
            "linear:o_proj",
            "--candidate",
            "neg:order",
            "--kinds",
            "cancel",
            "--checks",
            "compare",
            "--criterion",
            "out=bound:0.99999:2e-3",
        ],
    ),
    (
        "group",
        "reject",
        [
            "--segment",
            "linear:o_proj",
            "--candidate",
            "neg:group",
            "--kinds",
            "randn,spiky",
            "--checks",
            "compare",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "tie",
        "reject",
        [
            "--segment",
            "select",
            "--candidate",
            "neg:tie",
            "--kinds",
            "tie",
            "--checks",
            "compare",
            "--contexts",
            "edge,30000",
            "--expect-reject",
            "compare|",
        ],
    ),
    # one value a representable step off where a step has more than one request: every width
    # against the first, under the exact statement (by bytes the comparison with SGLang catches it)
    (
        "rowdep",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:rowdep",
            "--criterion",
            "o=exact",
            "--rows-groups",
            "8,16,24,32",
            "--checks",
            "compare,rows",
            "--contexts",
            "30000",
            "--expect-reject",
            "rows|",
        ],
    ),
    # across the split counts SGLang's own attention is not row independent
    (
        "sparse rows, SGLang's own",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--checks",
            "rows",
            "--contexts",
            "30000",
            "--rows-groups",
            "8,16,24,32",
            "--expect-reject",
            "rows|",
        ],
    ),
    # within one split count SGLang's attention is row independent: 8 against 16 rows, 24 against 32
    (
        "sparse rows within a split count",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--checks",
            "rows",
            "--contexts",
            "edge,30000",
            "--rows-groups",
            "8,16/24,32",
        ],
    ),
    (
        "sparse by bytes, within a split count",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--criterion",
            "o=bytes",
            "--rows-groups",
            "8,16/24,32",
            "--contexts",
            "30000",
        ],
    ),
    (
        "rowdep within a split count",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:rowdep",
            "--checks",
            "rows",
            "--contexts",
            "30000",
            "--rows-groups",
            "8,16/24,32",
            "--expect-reject",
            "rows|",
        ],
    ),
    # the first width of a group is held to itself: the request in another place of the step
    (
        "sparse rows at a group's first width",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--checks",
            "rows",
            "--widths",
            "24",
            "--contexts",
            "edge,30000",
        ],
    ),
    (
        "rowdep at a group's first width",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:rowdep",
            "--checks",
            "rows",
            "--widths",
            "24",
            "--contexts",
            "30000",
            "--expect-reject",
            "rows|",
        ],
    ),
    (
        "nocache",
        "reject",
        [
            "--segment",
            "front",
            "--candidate",
            "neg:nocache",
            "--checks",
            "compare",
            "--expect-reject",
            "|state:idx_k",
        ],
    ),
    (
        "padwrite, SGLang's own",
        "reject",
        [
            "--segment",
            "front",
            "--candidate",
            "ref",
            "--checks",
            "padwrite",
            "--expect-reject",
            "padwrite|",
        ],
    ),
    (
        "baked",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:baked",
            "--checks",
            "graph",
            "--expect-reject",
            "graph|",
        ],
    ),
    (
        "baked, front",
        "reject",
        [
            "--segment",
            "front",
            "--candidate",
            "neg:baked",
            "--checks",
            "graph",
            "--expect-reject",
            "graph|",
        ],
    ),
    # the same behind an adapter that hands back its launch's buffers at every call: the
    # check compares its own copy of what the replay left, not the buffer the eager call
    # has written since
    (
        "stale",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:stale",
            "--checks",
            "graph",
            "--widths",
            "8,16",
            "--expect-reject",
            "graph|",
        ],
    ),
    (
        "padleak",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:padleak",
            "--checks",
            "pad",
            "--expect-reject",
            "pad|",
        ],
    ),
    # under the exact statement (--criterion o=exact, out=exact:1.001: a stage with another
    # structure of its sums): a candidate less exact than SGLang (its output rounded to 7 bits)
    (
        "coarse",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:coarse",
            "--criterion",
            "o=exact",
            "--checks",
            "compare",
            "--contexts",
            "30000",
            "--expect-reject",
            "@exact",
        ],
    ),
    (
        "coarse, attn_core",
        "reject",
        [
            "--segment",
            "attn_core",
            "--candidate",
            "neg:coarse",
            "--criterion",
            "o=exact",
            "--checks",
            "compare",
            "--contexts",
            "30000",
            "--expect-reject",
            "@exact",
        ],
    ),
    (
        "coarse, experts",
        "reject",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:coarse",
            "--criterion",
            "out=exact:1.001",
            "--checks",
            "compare",
            "--expect-reject",
            "@exact",
        ],
    ),
    # inputs that are not regular: SGLang's own op passes, and holds the other requests' rows
    *[
        (
            f"special {name}",
            "pass",
            ["--segment", name, "--candidate", "ref", "--checks", "special"] + more,
        )
        for name, more in [
            ("linear:o_proj", []),
            ("linear:qkv_idx", ["--widths", "8,32"]),
            ("linear:shared_gate_up", ["--widths", "8,32"]),
            ("linear:draft_qkv", ["--widths", "7,28"]),
            ("norm", []),
            ("norm0", []),
            ("front", []),
            ("attn_front", ["--widths", "8,32"]),
            ("select", ["--contexts", "edge,30000"]),
            ("sparse", ["--contexts", "edge,30000"]),
            ("attn_core", ["--contexts", "edge,30000"]),
            ("window", []),
            ("router", []),
            ("experts", []),
            ("swiglu:shared", []),
            ("mlp:shared", ["--widths", "8,32"]),
            ("mlp:dense", ["--widths", "8,32"]),
            ("draft_kv", []),
        ]
    ],
    # after the other checks of a width (the graph check replays other requests in a held case's buffers)
    (
        "special front, every check",
        "pass",
        [
            "--segment",
            "front",
            "--candidate",
            "ref",
            "--checks",
            "compare,twice,rows,graph,special",
            "--widths",
            "8,16",
        ],
    ),
    (
        "special window, every check",
        "pass",
        [
            "--segment",
            "window",
            "--candidate",
            "ref",
            "--checks",
            "compare,twice,rows,graph,special",
            "--widths",
            "7,14",
            "--contexts",
            "seg1,30000",
        ],
    ),
    # a stage that loses a bit of every value, on what stays finite of a spoiled request
    (
        "coarse, special sparse",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:coarse",
            "--criterion",
            "o=exact",
            "--checks",
            "special",
            "--contexts",
            "30000",
            "--widths",
            "8,16",
            "--expect-reject",
            "|o",
        ],
    ),
    # a stage that smooths a NaN over, or spreads one, under a tolerance and under bytes
    (
        "eatnan, sparse",
        "reject",
        [
            "--segment",
            "sparse",
            "--criterion",
            "o=exact",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--contexts",
            "30000",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "eatnan, window",
        "reject",
        [
            "--segment",
            "window",
            "--criterion",
            "o=exact",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--contexts",
            "seg1,30000",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "eatnan, experts",
        "reject",
        [
            "--segment",
            "experts",
            "--criterion",
            "out=exact:1.001",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "eatnan, router",
        "reject",
        [
            "--segment",
            "router",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "eatnan, norm",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--expect-reject",
            "special|",
        ],
    ),
    # a sparse attention that loads the keys a row does not see: a NaN at a later row's
    # position reaches the row (under the tolerance, and held to SGLang's bytes)
    (
        "seelate, sparse",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:seelate",
            "--criterion",
            "o=exact",
            "--checks",
            "compare,special",
            "--specials",
            "k:nan,klate:nan,vlate:inf",
            "--widths",
            "8,24",
            "--contexts",
            "edge",
            "--expect-reject",
            "late:",
        ],
    ),
    (
        "seelate, sparse by bytes",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:seelate",
            "--criterion",
            "o=bytes",
            "--checks",
            "compare,special",
            "--specials",
            "klate:inf,vlate:nan",
            "--widths",
            "16,32",
            "--contexts",
            "odd",
            "--expect-reject",
            "late:",
        ],
    ),
    # the window attention by bytes (its default): a bit less precise, a NaN smoothed
    # over, and a row whose scores are all -inf divided by its zero sum of P; the exact
    # statement (--criterion o=exact) still holds SGLang's own
    (
        "coarse, window by bytes",
        "reject",
        [
            "--segment",
            "window",
            "--candidate",
            "neg:coarse",
            "--checks",
            "compare",
            "--widths",
            "7,21",
            "--contexts",
            "seg1",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "eatnan, window by bytes",
        "reject",
        [
            "--segment",
            "window",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--widths",
            "7,14",
            "--contexts",
            "seg1",
            "--expect-reject",
            "special|",
        ],
    ),
    (
        "nodeno, window",
        "reject",
        [
            "--segment",
            "window",
            "--candidate",
            "neg:nodeno",
            "--checks",
            "compare,special",
            "--specials",
            "q:nan,noscore:ninf",
            "--widths",
            "7,14",
            "--contexts",
            "edge,seg1",
            "--expect-reject",
            "noscore:ninf|o",
        ],
    ),
    (
        "ref window, the exact statement",
        "pass",
        [
            "--segment",
            "window",
            "--candidate",
            "ref",
            "--criterion",
            "o=exact",
            "--checks",
            "compare,special",
            "--widths",
            "7,21",
            "--contexts",
            "seg1,30000",
        ],
    ),
    (
        "noscore, sparse by bytes",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--criterion",
            "o=bytes",
            "--checks",
            "compare,special",
            "--specials",
            "noscore:ninf,q:ninf",
            "--widths",
            "8,24",
            "--contexts",
            "edge,odd",
        ],
    ),
    (
        "morenan, sparse",
        "reject",
        [
            "--segment",
            "sparse",
            "--criterion",
            "o=exact",
            "--candidate",
            "neg:morenan",
            "--checks",
            "special",
            "--contexts",
            "30000",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "morenan, window",
        "reject",
        [
            "--segment",
            "window",
            "--criterion",
            "o=exact",
            "--candidate",
            "neg:morenan",
            "--checks",
            "special",
            "--contexts",
            "30000",
            "--expect-reject",
            "@where",
        ],
    ),
    (
        "morenan, norm",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:morenan",
            "--checks",
            "special",
            "--widths",
            "16",
            "--expect-reject",
            "special|",
        ],
    ),
    # the sparse attention, the router and the routed experts by bytes (their default): the exact
    # value rounded once (a score one f32 step off), a bit less precise, a NaN smoothed over; the
    # statements with a tolerance (--criterion o=exact, logits=sum, out=exact:1.001) let the first
    # through and still hold SGLang's own
    (
        "exactly rounded, sparse",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:best",
            "--checks",
            "compare",
            "--contexts",
            "30000",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "exactly rounded, sparse under the exact statement",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:best",
            "--criterion",
            "o=exact",
            "--checks",
            "compare",
            "--contexts",
            "30000",
        ],
    ),
    (
        "coarse, sparse by bytes",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:coarse",
            "--checks",
            "compare",
            "--contexts",
            "30000",
            "--widths",
            "8,24",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "eatnan, sparse by bytes",
        "reject",
        [
            "--segment",
            "sparse",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--contexts",
            "30000",
            "--widths",
            "8,16",
            "--expect-reject",
            "special|",
        ],
    ),
    (
        "ref sparse, the exact statement",
        "pass",
        [
            "--segment",
            "sparse",
            "--candidate",
            "ref",
            "--criterion",
            "o=exact",
            "--checks",
            "compare,twice,graph,special",
            "--widths",
            "8,24",
            "--contexts",
            "edge,30000",
        ],
    ),
    (
        "one step off, router",
        "reject",
        [
            "--segment",
            "router",
            "--candidate",
            "neg:logit",
            "--checks",
            "compare",
            "--expect-reject",
            "|logits",
        ],
    ),
    (
        "one step off, router under the exact sum's bound",
        "pass",
        [
            "--segment",
            "router",
            "--candidate",
            "neg:logit",
            "--criterion",
            "logits=sum",
            "--criterion",
            "weights=bound:0.999999:1e-5",
            "--checks",
            "compare",
        ],
    ),
    (
        "ref router, the exact sum's bound",
        "pass",
        [
            "--segment",
            "router",
            "--candidate",
            "ref",
            "--criterion",
            "logits=sum",
            "--criterion",
            "weights=bound:0.999999:1e-5",
            "--checks",
            "compare,twice,rows,graph,special",
        ],
    ),
    (
        "exactly rounded, experts",
        "reject",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:best",
            "--checks",
            "compare",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "exactly rounded, experts under the exact statement",
        "pass",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:best",
            "--criterion",
            "out=exact:1.001",
            "--checks",
            "compare",
        ],
    ),
    # one level below the sum: a product one f32 step off where the row's sum rounds the same
    (
        "one product off, experts",
        "reject",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:pick",
            "--checks",
            "compare",
            "--widths",
            "8,24",
            "--expect-reject",
            "|y",
        ],
    ),
    (
        "coarse, experts by bytes",
        "reject",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:coarse",
            "--checks",
            "compare",
            "--widths",
            "8,24",
            "--expect-reject",
            "compare|",
        ],
    ),
    (
        "eatnan, experts by bytes",
        "reject",
        [
            "--segment",
            "experts",
            "--candidate",
            "neg:eatnan",
            "--checks",
            "special",
            "--widths",
            "8,16",
            "--expect-reject",
            "special|",
        ],
    ),
    (
        "ref experts, the exact statement",
        "pass",
        [
            "--segment",
            "experts",
            "--candidate",
            "ref",
            "--criterion",
            "out=exact:1.001",
            "--checks",
            "compare,twice,rows,graph,special",
            "--widths",
            "8,24",
        ],
    ),
    # a candidate that hands back the same buffers at every call, with every second call
    # off: the check compares its own copies of two calls, not a buffer with itself
    (
        "unsteady",
        "reject",
        [
            "--segment",
            "norm",
            "--candidate",
            "neg:unsteady",
            "--checks",
            "twice",
            "--widths",
            "8,16",
            "--expect-reject",
            "twice|",
        ],
    ),
    (
        "narrow",
        "fail",
        ["--segment", "norm", "--candidate", "neg:narrow", "--checks", "compare"],
    ),
    (
        "raises",
        "fail",
        [
            "--segment",
            "norm",
            "--candidate",
            "gfx942_selfcheck:_raises",
            "--checks",
            "compare",
        ],
    ),
    (
        "locked criterion",
        "refused",
        [
            "--segment",
            "select",
            "--candidate",
            "ref",
            "--criterion",
            "topk_idx=bound:0.9:0.1",
        ],
    ),
]


def _raises(case):
    raise RuntimeError("a candidate that does not run")


def one(name, must, argv, log_dir):
    out = io.StringIO()
    t0 = time.time()
    try:
        rc = K.main(argv, out=out)
        refused = None
    except SystemExit as e:  # the arguments were refused
        rc, refused = 2, str(e)
    text = out.getvalue()
    if log_dir:
        with open(
            os.path.join(
                log_dir,
                name.replace(" ", "_").replace(",", "").replace("'", "") + ".log",
            ),
            "w",
        ) as f:
            f.write(text + (f"\nREFUSED: {refused}\n" if refused else ""))
    lines = text.splitlines()
    records = [
        ln
        for ln in lines
        if ln.startswith("CHECK PASS ") or ln.startswith("CHECK FAIL ")
    ]
    failed = [
        ln
        for ln in lines
        if ln.startswith("CHECK FAIL ") or ln.startswith("CHECK MISSING ")
    ]
    verdict = next(
        (ln for ln in reversed(lines) if ln.startswith("CHECK VERDICT ")), ""
    )
    if must == "pass":
        ok = rc == 0 and " PASS " in verdict[:20] and not failed
    elif must == "reject":
        ok = rc == 0 and any(ln.startswith("CHECK EXPECTATION MET") for ln in lines)
    elif must == "fail":
        ok = rc == 1 and bool(failed)
    else:  # refused
        ok = refused is not None
    print(
        f"SELFCHECK {'ok  ' if ok else 'WRONG'} [{must:7}] {name}: {len(records)} records, {len(failed)} failed or missing, {time.time() - t0:.1f} s"
        + (f" | refused: {refused}" if refused else ""),
        flush=True,
    )
    show = failed if (must == "pass" or not ok) else failed[:2]
    for ln in show[:12]:
        print(f"    {ln[:260]}", flush=True)
    if len(show) > 12:
        print(f"    ... {len(show) - 12} more", flush=True)
    for ln in lines:
        if ln.startswith("CHECK NOTE expected a rejection"):
            print(f"    {ln[:260]}", flush=True)
    if verdict:
        print(f"    {verdict[:260]}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        default="",
        help="names of RUNS, comma separated (a name's commas as ';')",
    )
    ap.add_argument("--part", default="1/1", help="I/N: every N-th run, from the I-th")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    only = {n.replace(";", ",") for n in a.only.split(",") if n}
    unknown = only - {r[0] for r in RUNS}
    if unknown:
        raise SystemExit(f"--only {sorted(unknown)}: {[r[0] for r in RUNS]}")
    first, _, step = a.part.partition("/")
    if not (first.isdigit() and step.isdigit() and 1 <= int(first) <= int(step)):
        raise SystemExit(f"--part {a.part}: I/N with 1 <= I <= N")
    part = RUNS[int(first) - 1 :: int(step)]
    if a.log:
        os.makedirs(a.log, exist_ok=True)
    print(f"SELFCHECK env {S.env_facts()}", flush=True)
    done = [
        (name, one(name, must, argv, a.log))
        for name, must, argv in part
        if not only or name in only
    ]
    wrong = [name for name, ok in done if not ok]
    print(
        f"SELFCHECK {'PASS' if done and not wrong else 'FAIL'}: {len(done) - len(wrong)} of {len(done)} runs"
        f"{'' if a.part == '1/1' else f' (part {a.part} of the {len(RUNS)})'} did what they must"
        + (f"; wrong: {wrong}" if wrong else ""),
        flush=True,
    )
    return 0 if done and not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
