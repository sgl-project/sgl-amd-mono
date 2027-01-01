# SPDX-License-Identifier: Apache-2.0
"""Check a stage or a launch of the MiniMax-M3.1-Flash gfx942 (MI300X) monokernels
against SGLang's own op on the same inputs, one segment a run, on one card:

    python test/kernels/minimax_m31/check_gfx942.py --segment linear:o_proj \\
        --candidate path/to/adapter.py:o_proj

``--segment``: one of ``gfx942_segments.SEGMENTS`` (``--list`` prints them with their
inputs, outputs and default criteria). ``--candidate``: ``ref`` (SGLang's op itself: a
run of the check on a candidate known to be right), ``neg:<name>`` (a candidate wrong
on purpose, ``gfx942_negatives``) or ``<module or file.py>:<callable>``, a function
``fn(case) -> {output: tensor}`` (``gfx942_segments.Case``); a ``fn.prepare(weights)``
is called once before the first run, for what a launch builds at load. A candidate
keeps every launch object it runs for as long as it can be called: the graph check
replays a graph of its call after the call returned, and a launch object that is
freed takes its kernels with it. It may hand back the same buffers at every call (a
launch's outputs are its buffers): the check copies what a call returned, and what a
replay left in the buffers its captured call returned, before the next call.

Checks (``--checks``; the first four by default), each at every width of ``--widths``
(8, 16, 24, 32 rows; 7, 14, 21, 28 for a draft segment), input kind and context:

  compare   the candidate's outputs against SGLang's by each output's criterion:
            SGLang's bytes, unless ``--criterion`` declares another for a stage
            that is not bitwise by design (``--criterion o=exact``, ``--criterion
            out=bound:0.99999:2e-3``; ``--list`` shows a segment's outputs; cache
            writes and the selected blocks stay bytes), and the caches it wrote,
            whole, by bytes
  twice     the same inputs twice: the same bytes (outputs and caches)
  rows      a request alone against the same request among others and in another
            place of the step: the same bytes for its rows and its cache slots.
            ``--rows-groups 8,16/24,32`` compares within each group of widths only
            (the first width of a group against the others): for a stage held to
            SGLang's bits where SGLang's own result follows the step's width (its
            sparse attention splits a row's blocks in 16 parts at 8 and 16 rows, in
            8 at 24 and 32). It is the default of the segments that end in that
            attention; ``--rows-groups 8,16,24,32`` holds every width to the first.
            The first width of a group has no other width to be held to: with more
            than one request it is held to itself (the request in another place of
            that step), and with one request nothing is compared at it, which the
            run says where that width is the only one of its group
  graph     a CUDA graph of the call, replayed on another step's values in the same
            buffers, against the eager call on those values: the same bytes
  pad       (on request) a step with a trailing padding request: the other
            requests' rows and slots are the bytes of the step without it
  padwrite  (on request) and the padding slot keeps its bytes
  special   (on request) the step's last request with inputs that are not regular
            (a NaN, a NaN with a payload, +-Inf, values whose products leave f32,
            zeros, negative zeros, subnormals; in an input or in a cache key it
            attends to; ``--specials`` picks some, ``--list`` shows a segment's):
            a bitwise output and every cache by bytes; an output with a tolerance
            by where its NaN and Inf are and, over the finite elements of that
            request, by its criterion (with a slack of 1.25 at least); the other
            requests' rows by bytes against the regular step. At the first input
            kind only.

``--weights random|real`` (``--layer``, ``--rank`` for the checkpoint's), ``--kinds``,
``--contexts`` (``edge``: prefixes around the block and top-k edges; or a length such
as 100000), ``--digest FILE`` (record the candidate's output digests, or with
``--digest-mode verify`` require the recorded ones: a later version with the same
arithmetic reproduces them).

Every comparison prints one ``CHECK`` line with the shape and rows it read. The run
passes when every comparison it announced has a passing record and none failed: a run
that compared nothing fails. ``--expect-reject KEY`` inverts that for a candidate that
must be caught: the run then passes when a record whose key contains ``KEY`` failed on
content, and none on a shape or an exception.
"""

import argparse
import contextlib
import gc
import importlib
import importlib.util
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gfx942_cases as C  # noqa: E402
import gfx942_judge as J  # noqa: E402
import gfx942_negatives as N  # noqa: E402
import gfx942_segments as G  # noqa: E402
import gfx942_stock as S  # noqa: E402

CHECKS = ("compare", "twice", "rows", "graph", "pad", "padwrite", "special")
DEFAULT_CHECKS = (
    "compare",
    "twice",
    "rows",
    "graph",
)  # a launch is built for whole requests: no padding rows
# A world holds 8 requests. Requests of a step -> (its order, another order with
# request 0 elsewhere: the rows check); a graph is replayed on other requests.
ORDERS = {
    1: ([0], [1]),
    2: ([0, 1], [1, 0]),
    3: ([0, 1, 2], [2, 0, 1]),
    4: ([0, 1, 2, 3], [3, 2, 1, 0]),
}
OTHERS = {n: list(range(4, 4 + n)) for n in ORDERS}
# one block; 16 -> 17 blocks inside the rows; a block edge inside the rows; aligned;
# and four more of the kind for the requests a graph is replayed on
EDGE_PREFIXES = [100, 2045, 5117, 4096, 130, 2043, 5125, 4090]


def prefixes_of(context: str, segment=None):
    """The committed prefixes of a world's 8 requests: ``edge``, a segment's named set
    (``NAMED_PREFIXES``), or a context length and seven shorter ones."""
    if context == "edge":
        return list(getattr(segment, "EDGE_PREFIXES", EDGE_PREFIXES))
    named = getattr(segment, "NAMED_PREFIXES", {})
    if context in named:
        return list(named[context])
    c = int(context)
    return [max(1, c - d) for d in (0, 4321, 77, 12345, 300, 5000, 1130, 9999)]


_CANDIDATE_FILES = {}


@contextlib.contextmanager
def capturing(graph):
    """``torch.cuda.graph(graph)`` with the collector held off: an object freed inside
    a capture can unload a compiled module, which HIP refuses there and which
    invalidates the capture."""
    gc.collect()
    torch.cuda.synchronize()
    was = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.graph(graph):
            yield
    finally:
        if was:
            gc.enable()


def load_candidate(spec: str, segment):
    if spec == "ref":
        return segment.reference
    if spec.startswith("neg:"):
        return N.build(spec[4:], segment)
    target, _, name = spec.rpartition(":")
    if not target:
        raise SystemExit(
            f"--candidate {spec!r}: ref, neg:<name> or <module or file.py>:<callable>"
        )
    if target.endswith(".py"):
        # one module a file for the whole process: a run's module holds its compiled
        # launches, and dropping it would unload them whenever the collector next
        # runs, a later run's graph capture included (which that invalidates)
        module = _CANDIDATE_FILES.get(target)
        if module is None:
            loaded = importlib.util.spec_from_file_location("gfx942_candidate", target)
            module = importlib.util.module_from_spec(loaded)
            loaded.loader.exec_module(module)
            _CANDIDATE_FILES[target] = module
    else:
        module = importlib.import_module(target)
    return getattr(module, name)


class Run:
    """One run of the check: a segment, a candidate, and the ledger."""

    def __init__(self, args, out=None):
        self.args = args
        self.seg = G.SEGMENTS[args.segment]
        self.dev = torch.device("cuda")
        rpr = self.seg.rows_per_req
        self.widths = (
            [int(w) for w in args.widths.split(",") if w]
            if args.widths
            else [rpr * n for n in (1, 2, 3, 4)]
        )
        bad = [w for w in self.widths if w % rpr or not 1 <= w // rpr <= 4]
        if bad:
            raise SystemExit(
                f"--widths {bad}: {self.seg.name} takes {rpr}, {2 * rpr}, {3 * rpr} or {4 * rpr} rows"
            )
        self.kinds = args.kinds.split(",") if args.kinds else list(self.seg.kinds)
        if args.weights == "real":
            self.kinds = [k for k in self.kinds if k != "cancel"]
        default = getattr(
            self.seg,
            "DEFAULT_CONTEXTS",
            ["edge", "30000"] if self.seg.reads_prefix else ["edge"],
        )
        self.contexts = args.contexts.split(",") if args.contexts else list(default)
        self.checks = args.checks.split(",") if args.checks else list(DEFAULT_CHECKS)
        # the rows check's groups of widths: the first width of a group is what the others are held to
        self.group_of = {w: 0 for w in self.widths}
        self.rows_groups = args.rows_groups or self.seg.rows_groups
        if self.rows_groups:
            groups = [
                [int(v) for v in g.split(",") if v] for g in self.rows_groups.split("/")
            ]
            named = [w for g in groups for w in g]
            if sorted(named) != sorted(set(named)) or any(
                w not in named for w in self.widths
            ):
                raise SystemExit(
                    f"--rows-groups {self.rows_groups}: every width of {self.widths} in one group"
                )
            self.group_of = {w: n for n, g in enumerate(groups) for w in g}
        self.group_first = {
            g: min(w for w in self.widths if self.group_of[w] == g)
            for g in set(self.group_of[w] for w in self.widths)
        }
        unknown = [c for c in self.checks if c not in CHECKS]
        if unknown:
            raise SystemExit(f"--checks {unknown}: {CHECKS}")
        self.specials = []
        if "special" in self.checks:
            known = self.seg.specials()
            self.specials = args.specials.split(",") if args.specials else list(known)
            unknown = [n for n in self.specials if n not in known]
            if unknown or not self.specials:
                raise SystemExit(f"--specials {unknown}: {self.seg.name} has {known}")
        self.shown = {}  # special case -> [runs, runs that left a NaN or an Inf in SGLang's]
        self.criteria = dict(self.seg.outputs)
        for item in args.criterion or []:
            name, _, text = item.partition("=")
            if name not in self.criteria:
                raise SystemExit(
                    f"--criterion {item}: {self.seg.name} has outputs {sorted(self.criteria)}"
                )
            if name in self.seg.locked and text != "bytes":
                raise SystemExit(
                    f"--criterion {item}: {name} of {self.seg.name} is compared by bytes, whatever is declared"
                )
            self.criteria[name] = text
        if not args.specials and any(t != "bytes" for t in self.criteria.values()):
            # a case the exact reference does not cover runs where every output is
            # held to SGLang's bytes, or when --specials names it
            self.specials = [
                n for n in self.specials if n not in self.seg.bytes_specials
            ]
        self.title = (
            f"{self.seg.name} candidate={args.candidate} weights={args.weights}"
        )
        self.ledger = J.Ledger(self.title, out=out)
        self.digests = None
        if args.digest:
            self.digests = J.Digests(args.digest, args.digest_mode, S.env_facts())
        self.fn = None

    # ------------------------------------------------------------------ plumbing

    def call(self, fn, step, weights, kind, key, spoil=None):
        """A fresh case (with the special values ``spoil``, when given) and ``fn``'s
        outputs on it; None (and an error record) when ``fn`` raised or did not return
        a dict of tensors."""
        case = self.seg.case(step, weights, kind)
        try:
            if spoil is not None:
                self.seg.spoil(case, spoil)
            self.bind(fn, case)
            out = fn(case)
            torch.cuda.synchronize()
        except Exception as e:  # recorded: an exception is never a pass
            self.ledger.error(key, f"{type(e).__name__}: {str(e)[:300]}")
            if self.args.trace:
                traceback.print_exc()
            return case, None
        if not isinstance(out, dict):
            self.ledger.error(
                key, f"returned {type(out).__name__}, not a dict of outputs"
            )
            return case, None
        return case, self.copies(out)

    @staticmethod
    def copies(out):
        """The check's own copy of what a call handed back, or of what a replay left
        there: a candidate may hand back the buffers of its launch, the same at every
        call of a width, and two calls are not to be compared as one buffer with
        itself."""
        return {
            name: t.clone() if isinstance(t, torch.Tensor) else t
            for name, t in out.items()
        }

    @staticmethod
    def bind(fn, case):
        """A candidate's ``fn.bind(case)``: what it sets up for a case's buffers on the
        host (an address table), outside any graph capture."""
        bind = getattr(fn, "bind", None)
        if bind is not None:
            bind(case)

    def same(self, key, got, want, names, rows=None):
        """Bytes of each output ``names`` (``rows``: of those rows only)."""
        ok = True
        for name in names:
            g, w = got.get(name), want.get(name)
            if (
                rows is not None
                and isinstance(g, torch.Tensor)
                and isinstance(w, torch.Tensor)
            ):
                g, w = g[rows[0]], w[rows[1]]
            ok &= self.ledger.compare(f"{key}|{name}", g, w, J.Bytes())
        return ok

    def rows_runs(self, w):
        """The rows check's comparisons at the width ``w``: the step as it is and the
        step with the request in another place, each against the first width of the
        group; at that first width, the other place against the step as it is (a
        width of one request has no other place)."""
        if w > self.group_first[self.group_of[w]]:
            return ("main", "moved")
        return ("moved",) if w > self.seg.rows_per_req else ()

    def announce(self):
        led, seg = self.ledger, self.seg
        rpr = seg.rows_per_req
        outs = list(self.criteria)
        pools = [f"state:{p}" for p in seg.writes]
        for ctx in self.contexts:
            for kind in self.kinds:
                for w in self.widths:
                    base = f"{seg.name}|{ctx}|{kind}|w{w}"
                    if "compare" in self.checks:
                        for name, by_rows in seg.compare_names(self.criteria):
                            led.expect(
                                f"compare|{base}|{name}", rows=w if by_rows else None
                            )
                    if "twice" in self.checks:
                        for name in outs + pools:
                            led.expect(
                                f"twice|{base}|{name}",
                                rows=None if name.startswith("state:") else w,
                            )
                    if "graph" in self.checks:
                        for name in outs + pools:
                            led.expect(
                                f"graph|{base}|{name}",
                                rows=None if name.startswith("state:") else w,
                            )
                        led.expect(f"graph|{base}|replayed-other-values")
                    if "rows" in self.checks:
                        for which in self.rows_runs(w):
                            for name in outs + pools:
                                led.expect(f"rows|{base}:{which}|{name}", rows=rpr)
                    if "pad" in self.checks and w > rpr:
                        for name in outs:
                            led.expect(f"pad|{base}|{name}", rows=w - rpr)
                        for name in pools:
                            led.expect(f"pad|{base}|{name}")
                    if "padwrite" in self.checks and w > rpr:
                        for name in pools:
                            led.expect(f"padwrite|{base}|{name}")
                    if kind == self.kinds[0]:
                        for sp in self.specials:
                            for name in seg.special_names(self.criteria, w > rpr):
                                led.expect(f"special|{base}|{sp}|{name}")

    # -------------------------------------------------------------------- checks

    def notes(self, key, case, got, want):
        """Distances to an exact value, where the segment has one: what a declared
        bound can be read against."""
        seg = self.seg
        if (
            isinstance(seg, (G.Sparse, G.Window))
            and not self.criteria["o"].startswith("exact")
            and isinstance(got.get("o"), torch.Tensor)
            and got["o"].shape == want["o"].shape
        ):
            exact = seg.exact(case)
            ms, mc = J.metrics(want["o"], exact), J.metrics(got["o"], exact)
            self.ledger.note(
                f"{key}: against the f64 attention: SGLang cos={ms['cos']:.9f} rel={ms['rel']:.3e}; candidate cos={mc['cos']:.9f} rel={mc['rel']:.3e}"
            )
        if (
            isinstance(seg, G.Linear)
            and isinstance(got.get("out"), torch.Tensor)
            and got["out"].shape == want["out"].shape
        ):
            q, xs = S.act_quant(case.inputs["x"])
            exact, mag = S.fp8_exact(case.weights, q, xs)
            unit = (2.0**-24 * mag).clamp_min(1e-300)

            def roundings(t):
                d = t.double()
                half_ulp = torch.ldexp(
                    torch.ones_like(d), torch.frexp(d).exponent - 9
                ) * (d != 0)
                return float((((d - exact).abs() - half_ulp) / unit).max())

            self.ledger.note(
                f"{key}: f32 roundings of a partial sum beyond the final bf16 rounding, against the exact product of the quantized values: SGLang {roundings(want['out']):.2f}, candidate {roundings(got['out']):.2f}"
            )

    def one_width(self, world, weights, ctx, kind, w, base_alone):
        led, seg, fn = self.ledger, self.seg, self.fn
        rpr = seg.rows_per_req
        n = w // rpr
        main, moved = (world.step(o) for o in ORDERS[n])
        base = f"{seg.name}|{ctx}|{kind}|w{w}"
        outs = list(self.criteria)
        pools = list(seg.writes)

        got_case, got = self.call(fn, main, weights, kind, f"candidate|{base}")
        if got is None:
            return None
        for name, ok, detail in got.get("_claims", []):
            led.claim(f"claim|{base}|{name}", ok, detail)

        if "compare" in self.checks:
            want_case, want = self.call(
                seg.reference, main, weights, kind, f"reference|{base}"
            )
            if want is not None:
                seg.compare(led, base, self.criteria, got_case, got, want_case, want)
                self.notes(base, want_case, got, want)
                if self.digests is not None:
                    for name in outs:
                        if isinstance(got.get(name), torch.Tensor):
                            self.digests.check(led, f"{base}|{name}", got[name])
                    for p in pools:
                        self.digests.check(led, f"{base}|state:{p}", got_case.state[p])

        if "twice" in self.checks:
            again_case, again = self.call(fn, main, weights, kind, f"twice|{base}")
            if again is not None:
                self.same(f"twice|{base}", again, got, outs)
                for p in pools:
                    led.compare(
                        f"twice|{base}|state:{p}",
                        again_case.state[p],
                        got_case.state[p],
                        J.Bytes(),
                    )

        # A width is held to the first width of its group; where that one did not run
        # there is no record, and the announced ones are missing. The first width
        # itself is held to its own step.
        first = w == self.group_first[self.group_of[w]]
        held_to = (main, got_case, got) if first else base_alone
        if "rows" in self.checks and held_to is not None:
            alone_step, alone_case, alone = held_to
            slots = world.step_slots(alone_step.order[0])
            for which in self.rows_runs(w):
                if which == "main":
                    step, c, o = main, got_case, got
                else:
                    step = moved
                    c, o = self.call(fn, step, weights, kind, f"rows|{base}:{which}")
                if o is None:
                    continue
                place = step.place_of(alone_step.order[0])
                self.same(
                    f"rows|{base}:{which}",
                    o,
                    alone,
                    outs,
                    rows=(step.rows_of(place), alone_step.rows_of(0)),
                )
                for p in pools:
                    led.compare(
                        f"rows|{base}:{which}|state:{p}",
                        c.state[p][slots],
                        alone_case.state[p][slots],
                        J.Bytes(),
                    )

        if "graph" in self.checks:
            self.graph(
                world,
                weights,
                kind,
                main,
                moved,
                base,
                outs,
                pools,
                got,
                got_case.state,
            )

        if ("pad" in self.checks or "padwrite" in self.checks) and n > 1:
            self.pad(world, weights, kind, n, base, outs, pools)
        if kind == self.kinds[0]:
            for sp in self.specials:
                self.special(sp, weights, kind, main, base, got_case, got)
        return main, got_case, got

    def special(self, sp, weights, kind, main, base, regular_case, regular):
        """One special case on the step ``main``: the candidate and SGLang on the same
        spoiled inputs, and the candidate's regular run for the other requests."""
        seg, key = self.seg, f"special|{base}|{sp}"
        got_case, got = self.call(
            self.fn, main, weights, kind, f"{key}|candidate", spoil=sp
        )
        want_case, want = self.call(
            seg.reference, main, weights, kind, f"{key}|reference", spoil=sp
        )
        if got is None or want is None:
            return
        shown = seg.compare_special(
            self.ledger,
            key,
            self.criteria,
            got_case,
            got,
            want_case,
            want,
            regular_case,
            regular,
        )
        seen = self.shown.setdefault(sp, [0, 0])
        seen[0] += 1
        seen[1] += shown > 0

    def graph(
        self,
        world,
        weights,
        kind,
        main,
        moved,
        base,
        outs,
        pools,
        captured_on,
        captured_state,
    ):
        led, seg, fn = self.ledger, self.seg, self.fn
        key = f"graph|{base}"
        try:
            # a step of its own: the replay's values are copied into the held case's
            # buffers, the step's tensors among them, and ``main`` is other checks' too
            held = seg.case(world.step(list(main.order)), weights, kind)
            self.bind(fn, held)
            graph = torch.cuda.CUDAGraph()
            with capturing(graph):
                out = fn(held)
            torch.cuda.synchronize()
            other = seg.case(world.step(OTHERS[main.reqs]), weights, kind)
            held.load(
                other
            )  # the replay reads other requests from the captured buffers
            graph.replay()
            torch.cuda.synchronize()
            # what the replay left, copied before the candidate is called again: the
            # eager call may write the very buffers the captured call handed back
            out = self.copies(out)
            self.bind(fn, other)
            want = fn(other)
            torch.cuda.synchronize()
        except Exception as e:
            led.error(key, f"{type(e).__name__}: {str(e)[:300]}")
            if self.args.trace:
                traceback.print_exc()
            return
        self.same(key, out, want, outs)
        for p in pools:
            led.compare(f"{key}|state:{p}", held.state[p], other.state[p], J.Bytes())
        # the replay must have had something to follow: the other step's outputs are
        # not the ones of the step the graph was captured on
        moved_on = any(
            isinstance(want.get(n), torch.Tensor)
            and not J.same_bytes(want[n], captured_on[n])
            for n in outs
            if isinstance(captured_on.get(n), torch.Tensor)
        )
        moved_on = moved_on or any(
            not J.same_bytes(other.state[p], captured_state[p]) for p in pools
        )
        led.claim(
            f"{key}|replayed-other-values",
            moved_on,
            "the replayed step's outputs or cache writes differ from the captured step's"
            if moved_on
            else "the replayed step gives the captured step's outputs: the replay proves nothing",
        )
        del graph

    def pad(self, world, weights, kind, n, base, outs, pools):
        """``n - 1`` requests and a padding request at this width, against the
        ``n - 1`` requests alone."""
        led, seg, fn = self.ledger, self.seg, self.fn
        rpr = seg.rows_per_req
        order = ORDERS[n][0][: n - 1]
        padded_case, padded = self.call(
            fn, world.step(order, pad=1), weights, kind, f"pad|{base}"
        )
        plain_case, plain = self.call(
            fn, world.step(order), weights, kind, f"pad|{base}"
        )
        if padded is None or plain is None:
            return
        real = slice(0, (n - 1) * rpr)
        page = world.page_size
        if "pad" in self.checks:
            self.same(f"pad|{base}", padded, plain, outs, rows=(real, real))
            for p in pools:
                led.compare(
                    f"pad|{base}|state:{p}",
                    padded_case.state[p][page:],
                    plain_case.state[p][page:],
                    J.Bytes(),
                )
        if "padwrite" in self.checks:
            for p in pools:
                led.compare(
                    f"padwrite|{base}|state:{p}",
                    padded_case.state[p][:page],
                    getattr(world, p)[:page],
                    J.Bytes(),
                )

    # ----------------------------------------------------------------------- run

    def run(self) -> bool:
        args, led, seg = self.args, self.ledger, self.seg
        t0 = time.time()
        led.note(
            f"{self.title} | widths {self.widths} | kinds {self.kinds} | contexts {self.contexts} | checks {self.checks} | criteria {self.criteria} | rows groups {self.rows_groups or 'one'} | seed {args.seed}"
        )
        self.announce()
        if "rows" in self.checks:
            for g, first in sorted(self.group_first.items()):
                if sum(self.group_of[w] == g for w in self.widths) > 1:
                    continue
                led.note(
                    f"rows: width {first} is the only one of its group here, "
                    + (
                        "held to itself: a request in another place of the step"
                        if first > seg.rows_per_req
                        else "and one request: nothing is compared at it"
                    )
                )
        try:
            self.fn = load_candidate(args.candidate, seg)
            longest = max(max(prefixes_of(c, seg)) for c in self.contexts)
            args.max_position = longest + 64
            weights = seg.weights(args, self.dev)
            prepare = getattr(self.fn, "prepare", None)
            if prepare is not None:
                prepare(weights)
        except Exception as e:
            led.error(f"setup|{seg.name}", f"{type(e).__name__}: {str(e)[:300]}")
            if args.trace:
                traceback.print_exc()
            return self.finish(t0)
        for ctx in self.contexts:
            world = seg.world(prefixes_of(ctx, seg), args, self.dev)
            pristine = {p: getattr(world, p).clone() for p in ("k", "v", "idx_k")}
            for kind in self.kinds:
                base_alone = {}  # a group of widths -> its first width's step, case and outputs
                for w in sorted(self.widths):
                    g = self.group_of[w]
                    res = self.one_width(
                        world, weights, ctx, kind, w, base_alone.get(g)
                    )
                    if res is not None and g not in base_alone:
                        base_alone[g] = res
            # the world's own pools are read only: a run writes its copies
            kept = all(J.same_bytes(getattr(world, p), pristine[p]) for p in pristine)
            led.claim(
                f"readonly|{seg.name}|{ctx}",
                kept,
                "the caches a run was not given to write are unchanged"
                if kept
                else "a run wrote a cache it only reads",
            )
            del world, pristine
            torch.cuda.empty_cache()
        if self.specials:
            # a NaN or an Inf case that never reaches SGLang's output shows nothing (a
            # case that runs by bytes alone is not one of them: SGLang's output of it
            # may be finite, and is held as it is)
            bad = [
                sp
                for sp in self.specials
                if sp.partition(":")[2] in C.BITS and sp not in seg.bytes_specials
            ]
            hit = [sp for sp in bad if self.shown.get(sp, [0, 0])[1]]
            led.note(
                "special cases, runs that left a NaN or an Inf in SGLang's outputs or written cache rows: "
                + ", ".join(f"{sp} {b}/{a}" for sp, (a, b) in self.shown.items())
            )
            # where SGLang's own op smooths every one over (its FP8 linears take a NaN for a
            # number), a bitwise stage is still held to SGLang's bytes. A segment whose op
            # carries one to its outputs (``special_shown``) needs one to be there, or the
            # cases showed nothing; and so does any stage with a tolerance, which is held
            # to where the NaN are
            if bad and (
                seg.special_shown
                or any(text != "bytes" for text in self.criteria.values())
            ):
                led.claim(
                    f"special|{seg.name}|shown",
                    bool(hit),
                    f"{len(hit)} of the {len(bad)} NaN and Inf cases left a NaN or an Inf in SGLang's own outputs or written cache rows at least once",
                )
        return self.finish(t0)

    def finish(self, t0) -> bool:
        args, led = self.args, self.ledger
        if self.digests is not None:
            self.digests.save()
        passed = led.verdict()
        if args.expect_reject:
            caught = [
                r
                for r in led.records
                if r["status"] == "FAIL"
                and r["kind"] in ("content", "claim")
                and args.expect_reject in r["key"]
            ]
            broken = [
                r
                for r in led.records
                if r["status"] == "FAIL" and r["kind"] in ("form", "error")
            ]
            met = bool(caught) and not broken
            led.note(
                f"expected a rejection by a record with {args.expect_reject!r}: {len(caught)} such record(s) failed on content, {len(broken)} failed on a shape or an exception"
            )
            led._say(f"CHECK EXPECTATION {'MET' if met else 'NOT MET'} {self.title}")
            passed = met
        led.note(f"{time.time() - t0:.1f} s")
        if args.json:
            with open(args.json, "w") as f:
                json.dump(
                    {
                        "title": self.title,
                        "passed": passed,
                        "argv": sys.argv[1:],
                        "env": S.env_facts(),
                        "records": led.records,
                        "missing": led.missing(),
                    },
                    f,
                    indent=1,
                    default=str,
                )
        return passed


def parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--segment")
    ap.add_argument("--candidate", default="ref")
    ap.add_argument("--list", action="store_true", help="print the segments and exit")
    ap.add_argument("--widths", default="")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--contexts", default="")
    ap.add_argument("--checks", default="")
    ap.add_argument(
        "--rows-groups",
        default="",
        help="the rows check within groups of widths only, e.g. 8,16/24,32 (a segment's default: --list)",
    )
    ap.add_argument(
        "--specials",
        default="",
        help="with the special check: some of the segment's special cases (--list), comma separated",
    )
    ap.add_argument(
        "--criterion",
        action="append",
        help="<output>=bytes (the default) | <output>=exact[:<slack>] | logits=sum | <output>=bound:<cos_min>:<rel_max>",
    )
    ap.add_argument("--weights", default="random", choices=["random", "real"])
    ap.add_argument(
        "--layer",
        default="3",
        help="with --weights real: a target layer (7) or a draft layer (d2)",
    )
    ap.add_argument(
        "--rank",
        type=int,
        default=0,
        help="with --weights real: the TP4 rank whose slice is read",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--page-size", type=int, default=1)
    ap.add_argument(
        "--table-rows",
        type=int,
        default=0,
        help="rows of the position-to-slot table, the requests in its last ones: 40000 at --contexts 30000 puts them past 4 GiB of the table (4.8 GB a world; for the segments that read the table)",
    )
    ap.add_argument(
        "--grouped",
        default=None,
        type=lambda v: {"0": False, "1": True}[v],
        help="force SGLang's indexer: 1 grouped (verify_topk_idx), 0 one row at a time; default: the installed SGLang's gate",
    )
    ap.add_argument("--digest", default="")
    ap.add_argument("--digest-mode", default="record", choices=["record", "verify"])
    ap.add_argument("--expect-reject", default="")
    ap.add_argument("--json", default="")
    ap.add_argument(
        "--log",
        default="",
        help="append every record line to this file and print only the failed ones and the verdict",
    )
    ap.add_argument(
        "--trace",
        action="store_true",
        help="print the traceback of an exception a record reports",
    )
    return ap


def list_segments():
    for name, seg in G.SEGMENTS.items():
        rpr = seg.rows_per_req
        print(
            f"{name}: rows {[rpr * n for n in (1, 2, 3, 4)]}; inputs {list(seg.kinds)}; outputs {seg.outputs}; writes {list(seg.writes)}; always bytes {list(seg.locked)}; rows groups {seg.rows_groups or 'one'}; special cases {seg.specials()}"
        )
        print(f"    {' '.join((seg.__doc__ or '').split())}")


class _Tee:
    """Every line to ``log``; to ``out`` only what is not a passing record."""

    def __init__(self, out, log):
        self.out, self.log, self.line = out, log, ""

    def write(self, text):
        self.log.write(text)
        self.line += text
        while "\n" in self.line:
            line, _, self.line = self.line.partition("\n")
            if not line.startswith("CHECK PASS "):
                self.out.write(line + "\n")

    def flush(self):
        self.out.flush()
        self.log.flush()


def main(argv=None, out=None) -> int:
    """One run, or several in this process: their argument lists separated by
    ``--next`` (one card, one queueing; the exit code is 0 when all passed)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    runs, cur = [], []
    for a in argv:
        if a == "--next":
            runs.append(cur)
            cur = []
        else:
            cur.append(a)
    runs.append(cur)
    failed = []
    for i, one in enumerate(runs):
        args = parser().parse_args(one)
        if args.list:
            list_segments()
            continue
        if args.segment not in G.SEGMENTS:
            raise SystemExit(
                f"--segment {args.segment!r}: one of {sorted(G.SEGMENTS)} (--list)"
            )
        sink, log = out, None
        if args.log:
            log = open(args.log, "a")
            log.write(f"==== {' '.join(one)}\n")
            sink = _Tee(out if out is not None else sys.stdout, log)
        try:
            if not Run(args, out=sink).run():
                failed.append(i)
        finally:
            if log is not None:
                log.close()
    if len(runs) > 1:
        print(
            f"CHECK RUNS {'PASS' if not failed else 'FAIL'}: {len(runs) - len(failed)} of {len(runs)} runs passed"
            + (
                f"; failed: {[' '.join(runs[i][:4]) for i in failed]}" if failed else ""
            ),
            file=out if out is not None else sys.stdout,
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
