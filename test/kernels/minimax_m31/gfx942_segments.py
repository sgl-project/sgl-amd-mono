# SPDX-License-Identifier: Apache-2.0
"""The segments ``check_gfx942.py`` checks: for each, the weights as SGLang holds them
on gfx942, the inputs of a step, SGLang's own output on them (``reference``) and how
each output is judged.

A candidate is a callable ``fn(case) -> {output name: tensor}`` with the reference's
own signature: it reads ``case.inputs``, ``case.weights`` and the step's metadata
(``case.step``), writes the pools in ``case.state`` where the segment writes caches,
and returns the segment's outputs, each with the step's rows as its leading
dimension. The reference is such a callable too, so SGLang's op can stand in as a
candidate (the check of the check).

Criteria: ``bytes``, SGLang's bits, is the default of every output (and stays one
for the ``locked`` ones, cache writes and the selected blocks, whatever a stage
declares). The others are a stage's own declaration, by ``--criterion``:
``exact[:<slack>]`` for a stage that changes the structure of its sums on purpose
(the sparse attention, the routed experts), where SGLang's own result is itself an
approximation: the candidate's error against the exact value (f64) is at most
SGLang's (times ``slack``, 1 by default), and its distance to SGLang's result is
within the two errors' sum for every (row, head); ``sum`` for the router's scores
against the exact sum; ``bound:<cos>:<rel>`` and ``headcos:<cos>`` for a declared
numeric bound against SGLang.

The ``special`` check gives the last request of a step inputs
that are not regular (``Segment.specials``: a NaN, a NaN with a payload, the
infinities, values whose products leave f32, zeros, negative zeros, subnormals; in an
input or in a cache key the request attends to; for the sparse attention also in the
key of the request's last row, which its other rows do not see; for the two attentions
also a (row, head) whose scores are all -inf, ``noscore:ninf``, where every output is
held by bytes) and holds a candidate to SGLang's output on them: a bitwise output and every cache by bytes; an output with
a tolerance by where its NaN and its infinities are (``@where``: none smoothed over,
none made up) and, over the elements of that request that are finite in SGLang's
output, by its declared criterion with a slack of ``SPECIAL_SLACK`` at least; the
other requests' rows and cache slots by bytes against the candidate's own on the
regular inputs (``@others``).
"""

from types import SimpleNamespace

import gfx942_cases as C
import gfx942_judge as J
import gfx942_stock as S
import torch

BLOCK = S.BLOCK


class Case:
    """One call's operands. ``inputs`` and the step's tensors are fixed buffers a
    graph may capture; ``load`` copies another case's values into them in place."""

    def __init__(self, segment, step, weights, kind, inputs, state, extra=None):
        self.segment, self.step, self.weights, self.kind = segment, step, weights, kind
        self.inputs, self.state, self.extra = inputs, state, extra or {}
        self.rows = step.rows
        self.cache = {}  # a candidate's own per-case objects (``fn.bind``)

    def _buffers(self):
        s = self.step
        named = [(f"in.{k}", v) for k, v in sorted(self.inputs.items())]
        named += [(f"step.{k}", getattr(s, k)) for k in C.STEP_TENSORS]
        named += [(f"state.{k}", v) for k, v in sorted(self.state.items())]
        named += [
            (f"extra.{k}", v)
            for k, v in sorted(self.extra.items())
            if isinstance(v, torch.Tensor)
        ]
        return named

    def load(self, other) -> None:
        mine, theirs = self._buffers(), other._buffers()
        assert [n for n, _ in mine] == [n for n, _ in theirs]
        for (name, dst), (_, src) in zip(mine, theirs):
            assert dst.shape == src.shape and dst.dtype == src.dtype, name
            dst.copy_(src)


class Segment:
    name = ""
    rows_per_req = S.VERIFY_ROWS
    reads_prefix = False  # the output depends on the committed context
    kinds = ("randn",)
    outputs = {}  # output name -> default criterion
    locked = ()  # outputs that stay bytes whatever is declared
    # the rows check's groups of widths where --rows-groups names none ("": every
    # width against the first)
    rows_groups = ""
    writes = ()  # pools the segment writes: compared whole, by bytes
    special_inputs = ()  # inputs the special check spoils, a case each ("a+b": both at once)
    special_caches = ()  # caches it spoils one key of, a case each (``spoil_cache``)
    # more targets of ``spoil_cache`` a segment names in its ``specials``
    cache_targets = ("qk",)
    # cases of ``specials`` that run only where every output is held by bytes: the
    # exact reference has no value for them (``check_gfx942.py``; --specials overrides)
    bytes_specials = ()
    # SGLang's own op leaves a NaN or an Inf of the special cases in its outputs or in
    # the cache rows it writes: a run of those cases has to see one there, whatever the
    # outputs are held to. False where SGLang's op may smooth every one over (an FP8
    # linear takes a NaN for a number): there a run needs one only under a declared
    # tolerance, which is held to where the NaN are (``check_gfx942.py``)
    special_shown = False
    NOSCORE = "noscore:ninf"
    CACHE_SPECIALS = ("nan", "nanp", "inf", "ninf", "big")
    # On a spoiled case an ``exact`` output is held to SGLang's error over what stays
    # finite with this slack at least: the check is of where the NaN are, and this
    # statement only keeps the finite values from being anything. Over a part of a
    # request, and where one huge value or f32's own overflow decides the output, a
    # stage as exact as SGLang on regular inputs can be above SGLang's error (the
    # slack is above the largest such case seen); one that loses a bit of every value
    # is at 1.6 and more.
    SPECIAL_SLACK = 1.25

    def weights(self, args, device):
        raise NotImplementedError

    def world(self, prefixes, args, device):
        return C.World(
            prefixes,
            device,
            seed=args.seed,
            rows_per_req=self.rows_per_req,
            page_size=args.page_size,
            prefix_slots=self.reads_prefix,
            table_rows=getattr(args, "table_rows", 0) or None,
        )

    def inputs(self, step, weights, kind):
        raise NotImplementedError

    def extra(self, step, weights, kind, inputs):
        return {}

    def case(self, step, weights, kind) -> Case:
        inputs = self.inputs(step, weights, kind)
        pools = step.world.pools(self.writes) if self.writes else {}
        return Case(
            self,
            step,
            weights,
            kind,
            inputs,
            pools,
            self.extra(step, weights, kind, inputs),
        )

    def reference(self, case) -> dict:
        raise NotImplementedError

    exact_group = S.HEAD_DIM  # columns of a (row, head) of an ``exact`` output

    def compare_names(self, criteria):
        """The records of one comparison with SGLang: (name, whether the record reads
        every row of the step)."""
        names = []
        for name, text in criteria.items():
            names.append((name, True))
            if text.startswith("exact"):
                names.append((f"{name}@exact", True))
        return names + [(f"state:{p}", False) for p in self.writes]

    def compare(self, led, base, criteria, got_case, got, want_case, want) -> None:
        """Compare a candidate's outputs and cache writes with SGLang's."""
        for name, text in criteria.items():
            if text.startswith("exact"):
                self.compare_exact(
                    led,
                    f"compare|{base}|{name}",
                    text,
                    got.get(name),
                    want[name],
                    want_case,
                )
            else:
                led.compare(
                    f"compare|{base}|{name}",
                    got.get(name),
                    want[name],
                    J.parse_criterion(text),
                )
        for p in self.writes:
            led.compare(
                f"compare|{base}|state:{p}",
                got_case.state[p],
                want_case.state[p],
                J.Bytes(),
            )

    # ------------------------------------------------------------ special inputs

    def specials(self):
        """The names of the special check's cases: ``<input or cache>:<what>``."""
        names = [f"{t}:{w}" for t in self.special_inputs for w in C.SPECIALS]
        return names + [
            f"{t}:{w}" for t in self.special_caches for w in self.CACHE_SPECIALS
        ]

    def spoil(self, case, name) -> None:
        """Put the special values ``name`` into the last request of the case's step, in
        place (the same values for every case of this step: a candidate's and SGLang's)."""
        target, _, what = name.partition(":")
        step = case.step
        rows = step.rows_of(step.reqs - 1)
        if target in self.special_caches or target in self.cache_targets:
            self.spoil_cache(case, target, what, rows)
            return
        for inp in target.split("+"):
            C.spoil_rows(case.inputs[inp], rows, what, step.world.seed)

    def spoil_cache(self, case, target, what, rows) -> None:
        raise NotImplementedError

    @staticmethod
    def spoil_noscore(q, row, keys, slots, block=None) -> None:
        """``noscore``: head 2 of row ``row`` scores every key it can see -inf. One
        element of its q is -inf and the same element of those keys (``slots`` of the
        pool ``keys``, and the rows ``block`` of the step's own keys) is made positive,
        so every product with it is -inf and no sum meets a +inf. SGLang's kernels
        have a path of their own for a row whose scores are all -inf."""
        col = keys[slots, 0, 37].float().abs()
        keys[slots, 0, 37] = torch.where(col > 0, col, torch.ones_like(col)).to(
            keys.dtype
        )
        if block is not None:
            col = block[:, 37].float().abs()
            block[:, 37] = torch.where(col > 0, col, torch.ones_like(col)).to(
                block.dtype
            )
        q[row, 2 * S.HEAD_DIM + 37] = float("-inf")

    @staticmethod
    def spoil_key(pool, slot, what) -> None:
        """One key (or value) of a cache: a single element for a NaN or an infinity,
        the whole key 2^120 times its values for ``big``."""
        if what in C.BITS:
            C.poke(pool, (slot, 0, 37), C.BITS[what])
        elif what == "big":
            pool[slot] = (pool[slot].float() * 2.0**120).bfloat16()
        else:
            raise ValueError(what)

    def special_names(self, criteria, others: bool):
        """The records of one special case (``others``: the step has more requests
        than the spoiled one)."""
        names = []
        for name, text in criteria.items():
            names += [name] if text == "bytes" else [f"{name}@where", name]
        names += [f"state:{p}" for p in self.writes]
        if others:
            names += [f"{name}@others" for name in criteria] + [
                f"state:{p}@others" for p in self.writes
            ]
        return names

    def special_slack(self, slack, want_case):
        return max(slack, self.SPECIAL_SLACK)

    def compare_special(
        self, led, key, criteria, got_case, got, want_case, want, regular_case, regular
    ) -> int:
        """Compare a candidate with SGLang on a spoiled case (see the module's text).
        Returns how many elements of SGLang's outputs and written cache rows are not
        finite because of it: a case that leaves none shows nothing about NaN."""
        st = want_case.step
        last = st.rows_of(st.reqs - 1)
        shown = 0
        for name, text in criteria.items():
            g, w = got.get(name), want[name]
            if text == "bytes":
                led.compare(f"{key}|{name}", g, w, J.Bytes())
            else:
                led.compare(f"{key}|{name}@where", g, w, J.Where())
                self.special_finite(led, f"{key}|{name}", text, g, w, want_case, last)
            shown += int((J.classes(w) != 0).sum())
        loc = st.out_cache_loc
        for p in self.writes:
            led.compare(
                f"{key}|state:{p}", got_case.state[p], want_case.state[p], J.Bytes()
            )
            shown += int(
                (
                    J.classes(want_case.state[p][loc])
                    != J.classes(regular_case.state[p][loc])
                ).sum()
            )
        if st.reqs > 1:
            others = slice(0, last.start)
            for name in criteria:
                g, r = got.get(name), regular.get(name)
                if (
                    isinstance(g, torch.Tensor)
                    and isinstance(r, torch.Tensor)
                    and g.shape == r.shape
                ):
                    g, r = g[others], r[others]
                led.compare(f"{key}|{name}@others", g, r, J.Bytes())
            slots = torch.cat([st.world.step_slots(r) for r in st.order[:-1]])
            for p in self.writes:
                led.compare(
                    f"{key}|state:{p}@others",
                    got_case.state[p][slots],
                    regular_case.state[p][slots],
                    J.Bytes(),
                )
        return shown

    def special_finite(self, led, key, text, got, want, want_case, rows) -> None:
        """An ``exact`` output on a spoiled case: over the elements of the spoiled
        request's rows that are finite in SGLang's output, the candidate's error
        against the exact value is at most SGLang's times the declared slack, or
        ``SPECIAL_SLACK`` where that is more."""
        if (
            not isinstance(got, torch.Tensor)
            or got.shape != want.shape
            or got.dtype != want.dtype
        ):
            led.compare(key, got, want, J.Bytes())  # a record of the wrong form
            return
        if not text.startswith(
            "exact"
        ):  # a declared bound: the rows that are finite in SGLang's
            fin = (
                torch.isfinite(want[rows].float())
                .reshape(rows.stop - rows.start, -1)
                .all(1)
            )
            if fin.any():
                led.compare(
                    key, got[rows][fin], want[rows][fin], J.parse_criterion(text)
                )
            else:
                led.claim(
                    key,
                    True,
                    "no row of the spoiled request is finite in SGLang's output: nothing to hold to the bound",
                )
            return
        slack = self.special_slack(float(text.partition(":")[2] or 1.0), want_case)
        exact = self.exact(want_case)[rows]
        c, s = got[rows].double(), want[rows].double()
        n_rows, shape = int(c.shape[0]), tuple(c.shape)
        held = torch.isfinite(s) & torch.isfinite(exact)
        odd = int((torch.isfinite(s) & ~torch.isfinite(exact)).sum())
        n = int(held.sum())
        if odd:
            led.claim(
                key,
                False,
                f"the exact value is not finite at {odd} elements where SGLang's output is: the check's own reference does not cover this case",
                n_rows,
                shape,
            )
            return
        if n == 0:
            led.claim(
                key,
                True,
                "no element of the spoiled request is finite in SGLang's output: nothing to hold to the exact value",
                n_rows,
                shape,
            )
            return
        finite = bool(torch.isfinite(c)[held].all())
        zero = torch.zeros_like(exact)
        scale = torch.where(held, exact, zero).norm().clamp_min(1e-300)
        err_c = float(
            torch.where(held & torch.isfinite(c), c - exact, zero).norm() / scale
        )
        err_s = float(torch.where(held, s - exact, zero).norm() / scale)
        led.claim(
            key,
            finite and err_c <= slack * err_s,
            f"over the {n} elements of the spoiled request that are finite in SGLang's: relative error against the exact value: candidate {err_c:.4e}, "
            f"SGLang {err_s:.4e}, candidate / SGLang {err_c / max(err_s, 1e-300):.6f} (need <= {slack:g})",
            n_rows,
            shape,
        )

    def compare_exact(self, led, key, text, got, want, want_case) -> None:
        """The two statements of a stage that changes the structure of its sums:
        ``<key>@exact``, its relative error against the exact value is at most
        SGLang's (times the declared slack); ``<key>``, for every (row, head) its
        distance to SGLang's result is at most the two distances to the exact value
        added (and everything is finite)."""
        slack = float(text.partition(":")[2] or 1.0)
        if (
            not isinstance(got, torch.Tensor)
            or got.shape != want.shape
            or got.dtype != want.dtype
        ):
            led.compare(key, got, want, J.Bytes())  # a record of the wrong form
            led.error(
                f"{key}@exact",
                "no output of SGLang's form to hold against the exact value",
            )
            return
        rows, shape = int(got.shape[0]), tuple(got.shape)
        exact = self.exact(want_case)
        c, s = got.double(), want.double()
        finite = bool(torch.isfinite(c).all())
        ok, detail = self.error_statement(slack, c, s, exact, want_case)
        led.claim(f"{key}@exact", finite and ok, detail, rows, shape)

        def heads(t):
            return t.reshape(rows, -1, self.exact_group).norm(dim=-1)

        apart, room = heads(c - s), heads(c - exact) + heads(s - exact)
        ratio = (
            float((apart / room.clamp_min(1e-300)).max()) if finite else float("nan")
        )
        same = float((J._as_ints(got) == J._as_ints(want)).double().mean())
        led.claim(
            key,
            finite and bool((apart <= room * (1 + 1e-9)).all()),
            f"every (row, {self.exact_group} columns): |candidate - SGLang| <= |candidate - exact| + |SGLang - exact|, largest ratio {ratio:.3f}; "
            f"relative to SGLang {float((c - s).norm() / s.norm().clamp_min(1e-300)):.3e}; identical elements {100 * same:.1f}%",
            rows,
            shape,
        )


# --------------------------------------------------------------------------- FP8


def _error_statement(self, slack, c, s, exact, want_case):
    """(holds, text): the candidate's relative error against the exact value is at
    most ``slack`` times SGLang's, over the whole step."""
    scale = exact.norm().clamp_min(1e-300)
    err_c, err_s = float((c - exact).norm() / scale), float((s - exact).norm() / scale)
    return err_c <= slack * err_s, (
        f"relative error against the exact value: candidate {err_c:.4e}, SGLang {err_s:.4e}, "
        f"candidate / SGLang {err_c / max(err_s, 1e-300):.6f} (need <= {slack:g})"
    )


Segment.error_statement = _error_statement


class Linear(Segment):
    """One FP8 linear: bf16 [rows, K] -> bf16 [rows, N]. Random weights hold two equal
    K blocks (``twins``); the ``cancel`` inputs put large opposite values on them, so
    that their products cancel exactly and what is left depends on the order the K
    blocks are summed in: a stage with SGLang's values in another order differs."""

    kinds = ("randn", "spiky", "cancel")
    outputs = {"out": "bytes"}
    special_inputs = ("x",)
    CANCEL_GAIN = 2.0**14

    def __init__(self, shape: str):
        self.shape = shape
        self.name = f"linear:{shape}"
        self.k = S.FP8_LINEARS[shape][1]
        self.rows_per_req = S.DRAFT_ROWS if shape.startswith("draft") else S.VERIFY_ROWS

    def weights(self, args, device):
        if args.weights == "real":
            lin = S.real_fp8_linear(self.shape, args.layer, args.rank, device)
            lin.twins = None
            return lin
        nb = self.k // 128
        lin = S.random_fp8_linear(self.shape, args.seed + 1, device, twins=(0, nb // 2))
        return lin

    def inputs(self, step, weights, kind):
        if kind == "cancel":
            if weights.twins is None:
                raise ValueError("cancel inputs need the random weights' twin K blocks")
            a, b = weights.twins
            x = step.input(f"x_{self.shape}", self.k, "randn").clone()
            ca, cb = slice(a * 128, a * 128 + 128), slice(b * 128, b * 128 + 128)
            x[:, ca] = x[:, ca] * self.CANCEL_GAIN
            x[:, cb] = -x[:, ca]
            return {"x": x.contiguous()}
        return {"x": step.input(f"x_{self.shape}", self.k, kind)}

    def reference(self, case):
        return {"out": S.fp8_linear(case.weights, case.inputs["x"])}


# --------------------------------------------------------------------------- norm


class AddNorm(Segment):
    """The residual add and Gemma norm before a half layer: (x, residual) -> (normed,
    new residual), bf16 [rows, HIDDEN]."""

    name = "norm"
    kinds = ("randn", "spiky")
    outputs = {"out": "bytes", "residual": "bytes"}
    special_inputs = ("x", "x+residual")

    def weights(self, args, device):
        w = (
            S.real_norm_weight("post_attention_layernorm", args.layer, device)
            if args.weights == "real"
            else C.small_weight(args.seed, "norm_w", S.HIDDEN, device)
        )
        return SimpleNamespace(weight=w, module=S.gemma_norm(w))

    def inputs(self, step, weights, kind):
        return {
            "x": step.input("norm_x", S.HIDDEN, kind, 0.5),
            "residual": step.input("norm_res", S.HIDDEN, kind, 4.0),
        }

    def reference(self, case):
        out, residual = S.add_norm(
            case.weights.module, case.inputs["x"], case.inputs["residual"]
        )
        return {"out": out, "residual": residual}


class Norm0(Segment):
    """The Gemma norm without the add (layer 0's input norm, the tail's)."""

    name = "norm0"
    kinds = ("randn", "spiky")
    outputs = {"out": "bytes"}
    special_inputs = ("x",)

    def weights(self, args, device):
        w = (
            S.real_norm_weight("input_layernorm", args.layer, device)
            if args.weights == "real"
            else C.small_weight(args.seed, "norm0_w", S.HIDDEN, device)
        )
        return SimpleNamespace(weight=w, module=S.gemma_norm(w))

    def inputs(self, step, weights, kind):
        return {"x": step.input("norm0_x", S.HIDDEN, kind, 4.0)}

    def reference(self, case):
        return {"out": S.norm_only(case.weights.module, case.inputs["x"])}


# --------------------------------------------------------------------------- front


class Front(Segment):
    """The front stage after the fused projection: q / k and index q / k norms, RoPE,
    and the write of the rows' K, V and index K into the caches at the step's slots.
    ``fused`` bf16 [rows, 2560] = q | k | v | index q | index k."""

    name = "front"
    kinds = ("randn", "spiky")
    outputs = {"q": "bytes", "idx_q": "bytes"}
    writes = ("k", "v", "idx_k")
    locked = ("state:k", "state:v", "state:idx_k")
    special_inputs = ("fused",)

    def weights(self, args, device):
        if args.weights == "real":
            norms = S.real_qk_norms(args.layer, device)
        else:
            norms = SimpleNamespace(
                **{
                    n: C.small_weight(args.seed, f"front_{n}", S.HEAD_DIM, device)
                    for n in ("q", "k", "idx_q", "idx_k")
                }
            )
        rope, table = S.rope_table(args.max_position, device)
        return SimpleNamespace(norms=norms, rope=rope, rope_bf16=table)

    def inputs(self, step, weights, kind):
        return {"fused": step.input("fused", S.FUSED_ALL, kind, 2.0)}

    def reference(self, case):
        st, w = case.step, case.weights
        q, idx_q = S.front(
            case.inputs["fused"],
            st.positions,
            st.out_cache_loc,
            w.norms,
            w.rope_bf16,
            case.state["k"],
            case.state["v"],
            case.state["idx_k"],
            st.page_size,
        )
        return {"q": q, "idx_q": idx_q}


class AttnFront(Segment):
    """The attention half layer up to the caches as one piece: the residual add and the
    input norm (``attn_front``; ``attn_front0`` is layer 0's norm without the add) ->
    the fused q / k / v + index projection (block FP8) -> q / k and index q / k norms,
    RoPE and the cache write. ``x`` (and ``residual``) bf16 [rows, 6144] -> ``q``,
    ``idx_q`` (and the residual after the add); the K, V and index K caches by bytes.
    Each piece is SGLang's own op on SGLang's output of the piece before."""

    kinds = ("randn", "spiky")
    writes = ("k", "v", "idx_k")
    locked = ("state:k", "state:v", "state:idx_k")
    special_inputs = ("x",)

    def __init__(self, add: bool):
        self.add = add
        self.name = "attn_front" if add else "attn_front0"
        self.outputs = {
            "q": "bytes",
            "idx_q": "bytes",
            **({"residual": "bytes"} if add else {}),
        }

    def weights(self, args, device):
        if args.weights == "real":
            norm_w = S.real_norm_weight("input_layernorm", args.layer, device)
            qkv = S.real_fp8_linear("qkv_idx", args.layer, args.rank, device)
            norms = S.real_qk_norms(args.layer, device)
        else:
            norm_w = C.small_weight(args.seed, "attn_front_norm", S.HIDDEN, device)
            qkv = S.random_fp8_linear("qkv_idx", args.seed + 7, device)
            norms = SimpleNamespace(
                **{
                    n: C.small_weight(args.seed, f"front_{n}", S.HEAD_DIM, device)
                    for n in ("q", "k", "idx_q", "idx_k")
                }
            )
        rope, table = S.rope_table(args.max_position, device)
        return SimpleNamespace(
            norm_w=norm_w,
            module=S.gemma_norm(norm_w),
            qkv=qkv,
            norms=norms,
            rope=rope,
            rope_bf16=table,
        )

    def inputs(self, step, weights, kind):
        if not self.add:
            return {"x": step.input("attn_front_x", S.HIDDEN, kind, 4.0)}
        return {
            "x": step.input("attn_front_x", S.HIDDEN, kind, 0.5),
            "residual": step.input("attn_front_res", S.HIDDEN, kind, 4.0),
        }

    def reference(self, case):
        st, w, i = case.step, case.weights, case.inputs
        out = {}
        if self.add:
            xn, out["residual"] = S.add_norm(
                w.module, i["x"].clone(), i["residual"].clone()
            )
        else:
            xn = S.norm_only(w.module, i["x"])
        fused = S.fp8_linear(w.qkv, xn)
        out["q"], out["idx_q"] = S.front(
            fused,
            st.positions,
            st.out_cache_loc,
            w.norms,
            w.rope_bf16,
            case.state["k"],
            case.state["v"],
            case.state["idx_k"],
            st.page_size,
        )
        return out


# ------------------------------------------------------------- select and attention


class Select(Segment):
    """The 16 blocks each row attends to: index q bf16 [rows, 128] and the index K
    cache -> block ids int32 [rows, 16], ascending, -1 past a row's blocks. ``tie``
    inputs give a run of blocks one equal score that is the highest of every row, so
    that the cut of 16 falls inside the run: SGLang keeps the lowest block ids.
    ``neg`` inputs make every block's score negative, ``mixed`` the even blocks'."""

    name = "select"
    reads_prefix = True
    kinds = ("unit", "tie", "neg", "mixed")
    outputs = {"topk_idx": "bytes"}
    locked = ("topk_idx",)
    # the scores are not numbers where the index q or an index key is not: the blocks
    # SGLang then picks are the stage's to pick too (its maximum skips a NaN)
    special_inputs = ("idx_q",)
    special_caches = ("idx_k",)
    TIE_FIRST, TIE_COUNT, TIE_GAIN = 2, 24, 6.0

    def spoil_cache(self, case, target, what, rows) -> None:
        """Index keys the spoiled request's rows score: one key in the middle of each
        of its first three blocks, and its newest committed key."""
        st = case.step
        req = int(st.row_req[rows.start])
        prefix = int(st.row_seq_lens[rows.start]) - 1
        pool = case.extra[
            "idx_k"
        ].clone()  # the world's pool, or this kind's own: not this case's to write
        for pos in sorted(
            {min(b * BLOCK + 61, prefix - 1) for b in range(3)} | {prefix - 1}
        ):
            if pos >= 0:
                self.spoil_key(pool, int(st.req_to_token[req, pos]), what)
        case.extra["idx_k"] = pool

    def weights(self, args, device):
        return SimpleNamespace(grouped=args.grouped)

    def world(self, prefixes, args, device):
        world = super().world(prefixes, args, device)
        world.fill_step_rows()
        return world

    def _tie_direction(self, step):
        return C.rows_input(step.world.seed, "tie_dir", 0, 1, S.HEAD_DIM, "unit")[0].to(
            step.world.device
        )

    def inputs(self, step, weights, kind):
        idx_q = step.input("idx_q", S.HEAD_DIM, "unit")
        if kind != "unit":
            u = self._tie_direction(step).float()
            idx_q = (
                idx_q.float() + (self.TIE_GAIN if kind == "tie" else 1.0) * u[None, :]
            ).bfloat16()
        return {"idx_q": idx_q.contiguous()}

    def case(self, step, weights, kind) -> Case:
        case = super().case(step, weights, kind)
        w = step.world
        if kind == "tie":
            # one key along the tie direction at the same offset of every tied block:
            # the same bytes, so the same score for a row, above every other block's
            idx_k = w.idx_k.clone()
            key = (
                (self.TIE_GAIN * self._tie_direction(step).float())
                .bfloat16()
                .view(1, S.HEAD_DIM)
            )
            tied = {}
            for r in step.order:
                blocks = [
                    b
                    for b in range(self.TIE_FIRST, self.TIE_FIRST + self.TIE_COUNT)
                    if (b + 1) * BLOCK <= w.prefixes[r]
                ]
                row = w.table_row[r]
                for b in blocks:
                    idx_k[int(w.req_to_token[row, b * BLOCK + 5])] = key
                tied[r] = blocks
            case.extra = {"idx_k": idx_k, "tied": tied}
        elif kind in ("neg", "mixed"):
            # keys moved against the direction the queries lean to: every score of a
            # moved block is negative (``neg``: every block; ``mixed``: the even ones)
            idx_k = w.idx_k.clone()
            u = self._tie_direction(step).float().view(1, 1, S.HEAD_DIM)
            for r in step.order:
                n = w.prefixes[r] + w.rpr
                slot = w.req_to_token[w.table_row[r], :n].to(torch.int64)
                if kind == "mixed":
                    slot = slot[(torch.arange(n, device=slot.device) // BLOCK) % 2 == 0]
                idx_k[slot] = (idx_k[slot].float() - u).bfloat16()
            case.extra = {"idx_k": idx_k}
        else:
            case.extra = {"idx_k": w.idx_k}
        return case

    def reference(self, case):
        st = case.step
        topk = S.select(
            case.inputs["idx_q"],
            case.extra["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
            grouped=case.weights.grouped,
        )
        return {"topk_idx": topk[0]}


class Sparse(Segment):
    """The attention over the selected blocks and the merge of its parts: q bf16
    [rows, 2048], the K and V caches and the selection (SGLang's, of the same step) ->
    bf16 [rows, 2048]. SGLang's own op is not row independent (its split count follows
    the step's rows: 16 parts at 8 and 16 rows, 8 at 24 and 32, each part rounded to
    bf16 before the merge), and a stage that is SGLang's bits follows it: the rows
    check compares within a split count (``rows_groups``). ``--criterion o=exact`` is
    the statement of a stage with another structure of its sums: held to the exact
    attention, at every width alike (``--rows-groups 8,16,24,32``)."""

    name = "sparse"
    reads_prefix = True
    kinds = ("unit",)
    outputs = {"o": "bytes"}
    rows_groups = "8,16/24,32"
    special_inputs = ("q",)
    special_caches = ("k", "v")
    # rows of 3 to 15 blocks. At 24 and 32 rows SGLang's program takes two entries of
    # a row's selection: an odd count leaves a program one block, and the merge parts
    # without one. The first four requests of a world form its steps (3, 6, 9 and 12
    # blocks), the other four the steps a graph is replayed on (15, 4, 8 and 11)
    NAMED_PREFIXES = {"odd": [300, 700, 1100, 1500, 1900, 420, 900, 1300]}
    DEFAULT_CONTEXTS = ("edge", "odd", "30000")
    cache_targets = ("qk", "klate", "vlate", "noscore")
    bytes_specials = (Segment.NOSCORE,)
    special_shown = True

    def specials(self):
        late = [f"{t}:{w}" for t in ("klate", "vlate") for w in ("nan", "inf")]
        return super().specials() + ["qk:big"] + late + [self.NOSCORE]

    def stock_topk(self, case):
        """SGLang's selection of the case's rows, [1, rows, 16]."""
        return case.extra["topk_idx"]

    def spoil_cache(self, case, target, what, rows) -> None:
        """A key the third row of the spoiled request attends to: the first of the
        last block SGLang selects for it. ``qk:big``: one element of that row's q
        (head 2) at 2^120 and the same element of the key at 2^10, so that this one
        product leaves f32 in whatever order a score is summed. ``klate`` /
        ``vlate``: the key (the value) at the position of the request's last row,
        which lies in a block its other rows read and past what they see: SGLang's
        kernel does not load it for them."""
        st = case.step
        if target == "noscore":
            # every key of the request, up to its last row's own
            row = rows.start + 2
            seen = int(st.row_seq_lens[rows.stop - 1])
            slots = st.req_to_token[int(st.row_req[row]), :seen].long()
            case.extra["k"] = case.extra["k"].clone()
            self.spoil_noscore(case.inputs["q"], row, case.extra["k"], slots)
            return
        if target in ("klate", "vlate"):
            last = rows.stop - 1
            pos = int(st.row_seq_lens[last]) - 1
            slot = int(st.req_to_token[int(st.row_req[last]), pos])
            pool = target[0]
            case.extra[pool] = case.extra[pool].clone()
            self.spoil_key(case.extra[pool], slot, what)
            return
        row = rows.start + 2
        ids = self.stock_topk(case).reshape(st.rows, -1)[row]
        pos = int(ids[ids >= 0].max()) * BLOCK
        slot = int(st.req_to_token[int(st.row_req[row]), pos])
        pool = "k" if target == "qk" else target
        case.extra[pool] = case.extra[pool].clone()  # the world's pool is every case's
        if target == "qk":
            case.inputs["q"][row, 2 * S.HEAD_DIM + 37] = 2.0**120
            case.extra["k"][slot, 0, 37] = 2.0**10
        else:
            self.spoil_key(case.extra[pool], slot, what)

    def weights(self, args, device):
        return SimpleNamespace(grouped=args.grouped)

    def world(self, prefixes, args, device):
        world = super().world(prefixes, args, device)
        world.fill_step_rows()
        return world

    def inputs(self, step, weights, kind):
        return {
            "q": step.input("q", S.Q_SIZE, "unit"),
            "idx_q": step.input("idx_q", S.HEAD_DIM, "unit"),
        }

    def extra(self, step, weights, kind, inputs):
        w = step.world
        topk = S.select(
            inputs["idx_q"],
            w.idx_k,
            step.req_to_token,
            step.row_seq_lens,
            step.row_req,
            step.max_kv_len,
            step.page_size,
            grouped=weights.grouped,
        )
        return {"topk_idx": topk.contiguous(), "k": w.k, "v": w.v}

    def reference(self, case):
        st = case.step
        o = S.sparse_attn(
            case.inputs["q"],
            case.extra["k"],
            case.extra["v"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            case.extra["topk_idx"],
            st.page_size,
        )
        return {"o": o}

    def exact(self, case) -> torch.Tensor:
        return sparse_exact(
            case.step,
            case.inputs["q"],
            case.extra["topk_idx"],
            case.extra["k"],
            case.extra["v"],
        )


def sparse_exact(st, q, topk_idx, k_cache, v_cache) -> torch.Tensor:
    """The attention in f64 over the keys the selection (SGLang's [1, rows, 16]) and
    the rows' lengths leave, [rows, 2048]."""
    q = q.double().view(st.rows, S.Q_HEADS, S.HEAD_DIM)
    topk = topk_idx.reshape(st.rows, -1).to(torch.int64)
    off = torch.arange(BLOCK, device=q.device)
    pos = topk.clamp_min(0)[:, :, None] * BLOCK + off[None, None, :]  # [rows, 16, 128]
    seen = (topk[:, :, None] >= 0) & (pos < st.row_seq_lens[:, None, None])
    pos = pos.clamp_max(min(st.max_kv_len, st.req_to_token.shape[1]) - 1).view(
        st.rows, -1
    )  # past a row's length: masked
    slot = torch.gather(st.req_to_token[st.row_req].to(torch.int64), 1, pos)
    k = k_cache[slot][:, :, 0].double()  # [rows, keys, 128]
    v = v_cache[slot][:, :, 0].double()
    logit = torch.einsum("rhd,rnd->rhn", q, torch.nan_to_num(k)) * S.HEAD_DIM**-0.5
    logit = logit.masked_fill(~seen.view(st.rows, 1, -1), float("-inf"))
    p = torch.softmax(logit, dim=-1)
    return torch.einsum("rhn,rnd->rhd", p, torch.nan_to_num(v)).reshape(st.rows, -1)


class AttnCore(Sparse):
    """The block selection and the attention over the selected blocks as one piece: q
    bf16 [rows, 2048], index q bf16 [rows, 128] and the three caches -> the 16 blocks
    of every row (``topk_idx`` int32 [rows, 16], as the ``select`` segment's, by bytes
    whatever is declared) and the attention output. The selection is the candidate's to compute: the case does not hold it."""

    name = "attn_core"
    outputs = {"topk_idx": "bytes", "o": "bytes"}
    locked = ("topk_idx",)

    def stock_topk(self, case):
        st, i, e = case.step, case.inputs, case.extra
        return S.select(
            i["idx_q"],
            e["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
            grouped=case.weights.grouped,
        )

    def extra(self, step, weights, kind, inputs):
        w = step.world
        return {"k": w.k, "v": w.v, "idx_k": w.idx_k}

    def reference(self, case):
        st, i, e = case.step, case.inputs, case.extra
        topk = S.select(
            i["idx_q"],
            e["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
            grouped=case.weights.grouped,
        ).contiguous()
        case.cache["topk_idx"] = topk
        return {
            "topk_idx": topk[0],
            "o": S.sparse_attn(
                i["q"],
                e["k"],
                e["v"],
                st.req_to_token,
                st.row_seq_lens,
                st.row_req,
                topk,
                st.page_size,
            ),
        }

    def exact(self, case) -> torch.Tensor:
        return sparse_exact(
            case.step,
            case.inputs["q"],
            case.cache["topk_idx"],
            case.extra["k"],
            case.extra["v"],
        )


class AttnHalf(AttnFront):
    """The attention half layer but its o_proj: the front as one piece (``attn_front``),
    then, on the rows it wrote into the caches and the requests' committed context,
    the block selection and the attention. ``x`` (and ``residual``) -> ``q``,
    ``idx_q``, the residual after the add, ``topk_idx`` and the attention output
    ``o``; the three caches by bytes."""

    reads_prefix = True
    rows_groups = Sparse.rows_groups  # it ends in SGLang's sparse attention
    locked = AttnFront.locked + ("topk_idx",)
    # no special case: a NaN of x is a NaN of q and of index q, and SGLang's selection
    # on scores that are not numbers is not a thing a stage is held to
    special_inputs = ()

    def __init__(self, add: bool):
        super().__init__(add)
        self.name = "attn_half" if add else "attn_half0"
        self.outputs = {**self.outputs, "topk_idx": "bytes", "o": "bytes"}

    def weights(self, args, device):
        w = super().weights(args, device)
        w.grouped = args.grouped
        return w

    def reference(self, case):
        out = super().reference(case)
        st, s = case.step, case.state
        topk = S.select(
            out["idx_q"],
            s["idx_k"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            st.max_kv_len,
            st.page_size,
            grouped=case.weights.grouped,
        ).contiguous()
        out["topk_idx"] = topk[0]
        out["o"] = S.sparse_attn(
            out["q"],
            s["k"],
            s["v"],
            st.req_to_token,
            st.row_seq_lens,
            st.row_req,
            topk,
            st.page_size,
        )
        case.cache["exact"] = (out["q"], topk)
        return out

    def exact(self, case) -> torch.Tensor:
        q, topk = case.cache["exact"]
        return sparse_exact(case.step, q, topk, case.state["k"], case.state["v"])


class Window(Segment):
    """The DSpark draft block's attention: q bf16 [rows, 2048], the block's own K and
    V rows bf16 [rows, 128] and the draft's K and V caches -> bf16 [rows, 2048]. 7
    rows a request, all of them seeing each other and the last min(prefix, 4095)
    committed keys: row j the window keys n with window + j <= n + 4095. Before it
    attends, SGLang stores the block's K and V rows into the caches at the step's
    slots: the caches are compared too, by bytes whatever is declared. Inputs by the
    spread of the logits (``flat`` 1, ``mixed`` 3, ``peaky`` 8). A stage with another
    structure of the sums is held to the exact attention, a request at a time: its
    error is at most SGLang's, and at most ``SHORT_SLACK`` times SGLang's for a
    request whose committed prefix is under ``SHORT_PREFIX`` keys (the declared
    exception: with less than two segments of keys such a candidate can be slightly
    above SGLang, with 2000 keys and more it is below it)."""

    name = "window"
    rows_per_req = S.DRAFT_ROWS
    reads_prefix = True
    kinds = ("flat", "mixed", "peaky")
    # the draft's stage does the extend kernel's operations in their order:
    # SGLang's bytes. ``--criterion o=exact`` is the statement above, for a
    # stage that keeps another structure
    outputs = {"o": "bytes"}
    writes = ("k", "v")
    locked = ("state:k", "state:v")
    GAINS = {"flat": 1.0, "mixed": 3.0, "peaky": 8.0}
    SHORT_PREFIX, SHORT_SLACK = 256, 1.02
    special_inputs = ("q", "k_new", "v_new")
    special_caches = ("k", "v")
    cache_targets = ("qk", "noscore")
    bytes_specials = (Segment.NOSCORE,)
    special_shown = True

    def specials(self):
        return super().specials() + ["qk:big", self.NOSCORE]

    def spoil_cache(self, case, target, what, rows) -> None:
        """The newest committed key of the spoiled request (every row of its block
        attends to it). ``qk:big``: one element of the third row's q (head 2) at 2^120
        and the same element of that key at 2^10: one product that leaves f32."""
        st = case.step
        b = st.reqs - 1
        prefix = int(st.seq_lens[b])
        if target == "noscore":
            # the window's keys and the block's own
            first = max(0, prefix - S.WINDOW)
            slots = st.req_to_token[int(st.req_pool_indices[b]), first:prefix].long()
            self.spoil_noscore(
                case.inputs["q"],
                rows.start + 2,
                case.state["k"],
                slots,
                case.inputs["k_new"][rows],
            )
            return
        slot = int(st.req_to_token[int(st.req_pool_indices[b]), prefix - 1])
        if target == "qk":
            case.inputs["q"][rows.start + 2, 2 * S.HEAD_DIM + 37] = 2.0**120
            case.state["k"][slot, 0, 37] = 2.0**10
        else:
            self.spoil_key(case.state[target], slot, what)

    def error_statement(self, slack, c, s, exact, want_case):
        rpr, worst, bad = self.rows_per_req, {}, []
        for b, prefix in enumerate(want_case.step.seq_lens.tolist()):
            rows = slice(b * rpr, (b + 1) * rpr)
            scale = exact[rows].norm().clamp_min(1e-300)
            err_c, err_s = (
                float((c[rows] - exact[rows]).norm() / scale),
                float((s[rows] - exact[rows]).norm() / scale),
            )
            ratio = err_c / max(err_s, 1e-300)
            short = prefix < self.SHORT_PREFIX
            limit = max(slack, self.SHORT_SLACK) if short else slack
            name = (
                f"prefix < {self.SHORT_PREFIX} (need <= {limit:g})"
                if short
                else f"longer (need <= {limit:g})"
            )
            worst[name] = max(worst.get(name, 0.0), ratio)
            if not ratio <= limit:
                bad.append(
                    f"request {b} prefix {prefix}: candidate {err_c:.4e}, SGLang {err_s:.4e}, ratio {ratio:.6f}"
                )
        text = "relative error against the exact value, candidate / SGLang, the largest of the step's requests: "
        text += "; ".join(
            f"{name} {ratio:.6f}" for name, ratio in sorted(worst.items())
        )
        return not bad, text + ("" if not bad else " | NOT HELD: " + "; ".join(bad[:4]))

    # a few keys; a window not full; one key short of full; past full (rows lose keys)
    EDGE_PREFIXES = [5, 300, 4094, 4099, 9, 512, 4095, 4200]
    # around one and two 128-key segments, where the slack changes (SHORT_PREFIX): the
    # first four requests of a world form its steps, so the two sets put every one of
    # 127, 128, 129, 255, 256, 257 into the compared steps, 127 and 256 also alone
    NAMED_PREFIXES = {
        "seg1": [127, 128, 129, 255, 256, 257, 127, 256],
        "seg2": [256, 257, 255, 129, 127, 128, 257, 255],
    }
    DEFAULT_CONTEXTS = ("edge", "seg1", "seg2", "30000")

    def weights(self, args, device):
        return SimpleNamespace()

    def inputs(self, step, weights, kind):
        return {
            "q": step.input("wq", S.Q_SIZE, "unit", self.GAINS[kind]),
            "k_new": step.input("wk", S.HEAD_DIM, "unit"),
            "v_new": step.input("wv", S.HEAD_DIM, "randn"),
        }

    def reference(self, case):
        st, i, pools = case.step, case.inputs, case.state
        S.store_block_kv(
            i["k_new"], i["v_new"], pools["k"], pools["v"], st.out_cache_loc
        )
        o = S.window_attn(
            i["q"],
            i["k_new"],
            i["v_new"],
            pools["k"],
            pools["v"],
            st.req_to_token,
            st.seq_lens,
            st.req_pool_indices,
        )
        return {"o": o}

    def exact(self, case) -> torch.Tensor:
        """The attention in f64 over the keys each row sees, [rows, 2048]."""
        st, i = case.step, case.inputs
        dev = i["q"].device
        out = torch.empty(
            st.rows, S.Q_HEADS, S.HEAD_DIM, dtype=torch.float64, device=dev
        )
        l_ids = torch.arange(S.DRAFT_ROWS, device=dev)
        for b in range(st.reqs):
            rows = st.rows_of(b)
            prefix = int(st.seq_lens[b])
            win = min(prefix, S.WINDOW)
            slot = st.req_to_token[
                int(st.req_pool_indices[b]), prefix - win : prefix
            ].to(torch.int64)
            kw = torch.nan_to_num(case.state["k"][slot][:, 0].double())
            vw = torch.nan_to_num(case.state["v"][slot][:, 0].double())
            q = i["q"][rows].double().view(S.DRAFT_ROWS, S.Q_HEADS, S.HEAD_DIM)
            kd, vd = i["k_new"][rows].double(), i["v_new"][rows].double()
            seen = (win + l_ids[:, None]) <= (
                torch.arange(win, device=dev)[None, :] + S.WINDOW
            )
            sp = (torch.einsum("lhd,nd->lhn", q, kw) * S.HEAD_DIM**-0.5).masked_fill(
                ~seen[:, None, :], float("-inf")
            )
            sd = torch.einsum("lhd,md->lhm", q, kd) * S.HEAD_DIM**-0.5
            prob = torch.softmax(torch.cat([sp, sd], dim=-1), dim=-1)
            out[rows] = torch.einsum("lhn,nd->lhd", prob[..., :win], vw) + torch.einsum(
                "lhm,md->lhd", prob[..., win:], vd
            )
        return out.reshape(st.rows, -1)


# --------------------------------------------------------------------------- MoE


class Router(Segment):
    """The MoE router: the normed FFN input bf16 [rows, 6144] -> the scores before
    the gate (``logits`` f32 [rows, 128]), the 4 experts of every row (``ids`` int32
    [rows, 4], in SGLang's order) and their weights (f32 [rows, 4], summing to 2).

    The logits are 6144 products summed in f32, in the order of SGLang's BLAS: a
    stage held to SGLang's bytes sums them in that order. The route is judged twice:
    against SGLang's gate on the candidate's own logits, by bytes (``ids@own_logits``,
    ``weights@own_logits``), and end to end against SGLang's route on the rows whose
    4th and 5th biased scores are more than ``MARGIN`` apart.

    ``--criterion logits=sum`` is the statement of a stage that sums in another
    order: its logits against the exact sum, within (6144 - 1) f32 roundings of the
    products' magnitudes (SGLang's own logits are held to it as well); its weights
    then by a bound (``--criterion weights=bound:0.999999:1e-5``)."""

    name = "router"
    kinds = ("unit", "spiky")
    outputs = {"logits": "bytes", "ids": "bytes", "weights": "bytes"}
    special_inputs = ("x",)
    special_shown = True
    MARGIN = 1e-4

    def special_names(self, criteria, others: bool):
        names = [
            "logits@where",
            "logits",
            "ids@own_logits",
            "weights@own_logits",
            "weights@where",
        ]
        return names + (
            ["logits@others", "ids@others", "weights@others"] if others else []
        )

    def compare_special(
        self, led, key, criteria, got_case, got, want_case, want, regular_case, regular
    ) -> int:
        """On a spoiled case: the logits' NaN and infinities where SGLang's are, the
        rows whose logits are finite in SGLang's within the exact sum's bound, and the
        route SGLang's gate gives on the candidate's own logits, by bytes (a row of
        scores that are not numbers too: the gate's choice among them is SGLang's)."""
        w, x, st = want_case.weights, want_case.inputs["x"], want_case.step
        lg = got.get("logits")
        led.compare(f"{key}|logits@where", lg, want["logits"], J.Where())
        if isinstance(lg, torch.Tensor) and lg.shape == want["logits"].shape:
            fin = torch.isfinite(want["logits"]).all(dim=1)
            if criteria["logits"] == "bytes":  # declared SGLang's bits: a NaN for a NaN
                led.compare(f"{key}|logits", lg, want["logits"], J.Bytes(any_nan=True))
            elif fin.any():
                xs = x[fin].double()
                exact = xs @ w.gate.double().T
                slack = (S.HIDDEN - 1) * 2.0**-24 * (xs.abs() @ w.gate.double().abs().T)
                led.compare(
                    f"{key}|logits",
                    lg[fin],
                    None,
                    J.Within(exact, slack, mantissa_bits=24),
                )
            else:
                led.claim(
                    f"{key}|logits",
                    True,
                    "no row of SGLang's logits is finite: nothing to hold to the exact sum",
                )
            own_ids, own_weights = S.gate(lg.contiguous(), w.bias)
            led.compare(f"{key}|ids@own_logits", got.get("ids"), own_ids, J.Bytes())
            led.compare(
                f"{key}|weights@own_logits", got.get("weights"), own_weights, J.Bytes()
            )
        else:
            led.error(f"{key}|logits", "no logits of SGLang's form")
            led.error(
                f"{key}|ids@own_logits",
                "no logits of the candidate to run SGLang's gate on",
            )
        led.compare(
            f"{key}|weights@where", got.get("weights"), want["weights"], J.Where()
        )
        if st.reqs > 1:
            others = slice(0, st.rows_of(st.reqs - 1).start)
            for name in ("logits", "ids", "weights"):
                g, r = got.get(name), regular.get(name)
                if (
                    isinstance(g, torch.Tensor)
                    and isinstance(r, torch.Tensor)
                    and g.shape == r.shape
                ):
                    g, r = g[others], r[others]
                led.compare(f"{key}|{name}@others", g, r, J.Bytes())
        return int((J.classes(want["logits"]) != 0).sum())

    def weights(self, args, device):
        if args.weights == "real":
            gate, bias = S.real_router(args.layer, device)
        else:
            g = torch.Generator().manual_seed(C._seed(args.seed, "router"))
            gate = (
                (torch.randn(S.EXPERTS, S.HIDDEN, generator=g) * 0.02)
                .bfloat16()
                .to(device)
            )
            bias = (torch.randn(S.EXPERTS, generator=g) * 0.01).to(device)
        return SimpleNamespace(gate=gate, bias=bias)

    def inputs(self, step, weights, kind):
        return {"x": step.input("router_x", S.HIDDEN, kind)}

    def reference(self, case):
        logits = S.router_logits(case.inputs["x"], case.weights.gate)
        ids, weights = S.gate(logits, case.weights.bias)
        return {"logits": logits, "ids": ids, "weights": weights}

    def compare_names(self, criteria):
        return [
            ("logits", True),
            ("ids@own_logits", True),
            ("weights@own_logits", True),
            ("ids", False),
            ("weights", False),
        ]

    def compare(self, led, base, criteria, got_case, got, want_case, want):
        w, x = want_case.weights, want_case.inputs["x"]
        key = f"compare|{base}"
        if criteria["logits"] == "sum":
            exact = x.double() @ w.gate.double().T
            slack = (
                (S.HIDDEN - 1) * 2.0**-24 * (x.double().abs() @ w.gate.double().abs().T)
            )
            within = J.Within(exact, slack, mantissa_bits=24)
            ok, detail, _ = within.judge(want["logits"])
            led.note(f"{base}: SGLang's own logits against the exact sum: {detail}")
            led.compare(f"{key}|logits", got.get("logits"), None, within)
        else:
            led.compare(
                f"{key}|logits",
                got.get("logits"),
                want["logits"],
                J.parse_criterion(criteria["logits"]),
            )
        if (
            isinstance(got.get("logits"), torch.Tensor)
            and got["logits"].shape == want["logits"].shape
        ):
            own_ids, own_weights = S.gate(got["logits"].contiguous(), w.bias)
            led.compare(f"{key}|ids@own_logits", got.get("ids"), own_ids, J.Bytes())
            led.compare(
                f"{key}|weights@own_logits", got.get("weights"), own_weights, J.Bytes()
            )
        else:
            led.error(
                f"{key}|ids@own_logits",
                "no logits of the candidate to run SGLang's gate on",
            )
        top = (
            (want["logits"].sigmoid() + w.bias).topk(S.TOPK_EXPERTS + 1, dim=-1).values
        )
        clear = (top[:, S.TOPK_EXPERTS - 1] - top[:, S.TOPK_EXPERTS]) > self.MARGIN
        led.note(
            f"{base}: {int(clear.sum())} of {clear.numel()} rows have their 4th and 5th biased scores more than {self.MARGIN} apart"
        )
        if not clear.any():
            led.error(f"{key}|ids", "no row with a clear choice of experts")
            return
        for name in ("ids", "weights"):
            g = got.get(name)
            g = (
                g[clear]
                if isinstance(g, torch.Tensor) and g.shape == want[name].shape
                else g
            )
            led.compare(
                f"{key}|{name}", g, want[name][clear], J.parse_criterion(criteria[name])
            )


class Experts(Segment):
    """The routed experts of one rank: the normed FFN input bf16 [rows, 6144] and a
    route (``ids`` int32 [rows, 4], ``weights`` f32 [rows, 4]) -> the weighted sum of
    the rows' experts, bf16 [rows, 6144]. SGLang runs them through triton_kernels'
    grouped GEMMs and rounds the mid to bf16; a stage held to SGLang's bytes sums the
    products in that kernel's order. Inputs by how the step's rows share experts:
    ``spread`` (every row its own 4), ``same`` (a request's rows the same 4),
    ``pool8`` (every row of the step from one pool of 8).

    ``--criterion out=exact:1.001`` is the statement of a stage that sums the same
    products in another order, held to the exact sum. Its slack of 1.001 is by
    design: a stage that keeps SGLang's roundings and only reorders the two
    products' sums differs from it in single bf16 rounding flips, so its error
    against the exact value is SGLang's up to a few 1e-5 either way.

    A candidate held to SGLang's bytes may show the products the sum is made of too,
    ``y``: f32 [rows, 4, 6144], a row's four in the order of ``ids``. They are then
    held to the bytes of what SGLang's method hands its own reduce
    (``gfx942_stock.experts_picks``): products summed in another order can round to
    SGLang's ``out`` and still differ there. A candidate that shows none is not
    failed for it here (a stage's adapter may have nowhere to read them from): the
    run says in a note that this level was not compared. ``gfx942_four.py``, which
    the launches are checked with, fails a launch that shows none."""

    name = "experts"
    kinds = ("spread", "same", "pool8")
    outputs = {"out": "bytes"}
    exact_group = S.HIDDEN
    special_inputs = ("x",)
    special_shown = True

    def exact(self, case) -> torch.Tensor:
        i = case.inputs
        return S.experts_exact(case.weights.raw, i["x"], i["ids"], i["weights"])

    def weights(self, args, device):
        raw = (
            S.real_experts_raw(args.layer, args.rank, device)
            if args.weights == "real"
            else S.random_experts_raw(args.seed + 3, device)
        )
        return SimpleNamespace(raw=raw, method=S.build_experts(raw))

    def route(self, seed, req, kind, rows):
        g = torch.Generator().manual_seed(C._seed(seed, "route", req, kind))
        if kind == "spread":
            ids = torch.stack(
                [
                    torch.randperm(S.EXPERTS, generator=g)[: S.TOPK_EXPERTS]
                    for _ in range(rows)
                ]
            )
        elif kind == "same":
            ids = torch.randperm(S.EXPERTS, generator=g)[: S.TOPK_EXPERTS].repeat(
                rows, 1
            )
        elif kind == "pool8":
            pool = torch.randperm(
                S.EXPERTS,
                generator=torch.Generator().manual_seed(C._seed(seed, "pool8")),
            )[:8]
            ids = torch.stack(
                [
                    pool[torch.randperm(8, generator=g)[: S.TOPK_EXPERTS]]
                    for _ in range(rows)
                ]
            )
        else:
            raise ValueError(kind)
        w = torch.rand(rows, S.TOPK_EXPERTS, generator=g) + 0.05
        return ids.to(torch.int32), (
            S.ROUTED_SCALE * w / w.sum(-1, keepdim=True)
        ).float()

    def inputs(self, step, weights, kind):
        w = step.world
        reqs = list(step.order) + [f"pad{i}of{step.reqs}" for i in range(step.pad)]
        routes = [self.route(w.seed, r, kind, w.rpr) for r in reqs]
        return {
            "x": step.input("experts_x", S.HIDDEN, "unit"),
            "ids": torch.cat([r[0] for r in routes]).to(w.device).contiguous(),
            "weights": torch.cat([r[1] for r in routes]).to(w.device).contiguous(),
        }

    def reference(self, case):
        i = case.inputs
        out, y = S.experts_picks(case.weights.method, i["x"], i["ids"], i["weights"])
        return {"out": out, "y": y}

    def compare(self, led, base, criteria, got_case, got, want_case, want) -> None:
        super().compare(led, base, criteria, got_case, got, want_case, want)
        if criteria["out"] != "bytes":
            return
        # one level below the sum, where the sum is held to SGLang's bytes
        if "y" in got:
            led.compare(f"compare|{base}|y", got["y"], want["y"], J.Bytes())
        else:
            # said, not failed: a stage's adapter may have nowhere to read them from
            led.note(
                f"{base}: the candidate shows no routed products (y): its sum is held "
                "to SGLang's bytes, the four it is made of are not compared"
            )


class Swiglu(Segment):
    """The MLPs' clamped SwiGLU-OAI: bf16 [rows, 2 I] (gate | up) -> bf16 [rows, I],
    ``gate * sigmoid(1.702 gate) * (up + 1)`` with gate clamped above 7 and up to
    +-7. ``wide`` inputs reach the clamps."""

    kinds = ("randn", "wide", "spiky")
    outputs = {"out": "bytes"}
    special_inputs = ("gate_up",)
    GAINS = {"randn": 2.0, "wide": 6.0, "spiky": 1.0}

    def __init__(self, which: str, inter: int):
        self.name, self.inter = f"swiglu:{which}", inter

    def weights(self, args, device):
        return SimpleNamespace()

    def inputs(self, step, weights, kind):
        return {
            "gate_up": step.input(
                f"gu_{self.inter}",
                2 * self.inter,
                "spiky" if kind == "spiky" else "randn",
                self.GAINS[kind],
            )
        }

    def reference(self, case):
        return {"out": S.swiglu(case.inputs["gate_up"])}


class Mlp(Segment):
    """One rank's MLP as one piece: bf16 [rows, 6144] -> gate_up (FP8), SwiGLU, down
    (FP8) -> bf16 [rows, 6144], before the TP sum. ``shared``: a MoE layer's shared
    expert; ``dense``: the dense layers' and the draft's MLP."""

    kinds = ("randn", "spiky")
    outputs = {"out": "bytes"}
    special_inputs = ("x",)

    def __init__(self, which: str):
        self.name, self.which = f"mlp:{which}", which

    def weights(self, args, device):
        names = (f"{self.which}_gate_up", f"{self.which}_down")
        if args.weights == "real":
            linears = [
                S.real_fp8_linear(n, args.layer, args.rank, device) for n in names
            ]
        else:
            linears = [
                S.random_fp8_linear(n, args.seed + 5 + i, device)
                for i, n in enumerate(names)
            ]
        return SimpleNamespace(gate_up=linears[0], down=linears[1])

    def inputs(self, step, weights, kind):
        return {"x": step.input(f"mlp_{self.which}_x", S.HIDDEN, kind)}

    def reference(self, case):
        return {"out": S.mlp(case.weights.gate_up, case.weights.down, case.inputs["x"])}


class DraftKv(Segment):
    """The draft's KV write after a verify step: the gathered ``fc`` projection of the
    target's hidden states (``hidden`` bf16 [rows, 6144]) -> ``hidden_norm``, every
    draft layer's qkv projection, K head norm and RoPE -> the K and V rows of the
    draft's five pools (``k0`` .. ``v4``) at the step's slots, for the rows below each
    request's commit length (``commit_lens`` int32 a request, 1 .. 8). No output but
    the pools, which are SGLang's bytes whatever is declared."""

    name = "draft_kv"
    kinds = ("randn", "spiky")
    outputs = {}
    special_inputs = ("hidden",)
    writes = tuple(f"{kv}{i}" for i in range(S.DRAFT_LAYERS) for kv in ("k", "v"))
    locked = tuple(f"state:{n}" for n in writes)

    def weights(self, args, device):
        if args.weights == "real":
            raws = [
                S.real_fp8_linear("draft_qkv", f"d{i}", args.rank, device).raw
                for i in range(S.DRAFT_LAYERS)
            ]
            k_norms = [
                S.real_norm_weight("self_attn.k_norm", f"d{i}", device)
                for i in range(S.DRAFT_LAYERS)
            ]
            hidden_w = S.real_draft_weight("hidden_norm.weight", device)
        else:
            gen = torch.Generator(device=device).manual_seed(args.seed + 11)
            raws = [
                S.random_mxfp8(S.FUSED_MAIN, S.HIDDEN, gen)
                for _ in range(S.DRAFT_LAYERS)
            ]
            k_norms = [
                C.small_weight(args.seed, f"dkv_k_norm{i}", S.HEAD_DIM, device)
                for i in range(S.DRAFT_LAYERS)
            ]
            hidden_w = C.small_weight(args.seed, "dkv_hidden_norm", S.HIDDEN, device)
        rope, table = S.rope_table(args.max_position, device)
        rope = rope.to(device)
        return SimpleNamespace(
            hidden_norm_weight=hidden_w,
            hidden_norm=S.gemma_norm(hidden_w),
            layers=S.draft_kv_layers(raws, k_norms),
            rope=rope,
            rope_bf16=table,
        )

    def world(self, prefixes, args, device):
        world = super().world(prefixes, args, device)
        for name in self.writes:  # five layers' pools, the same fill
            setattr(world, name, world.k if name[0] == "k" else world.v)
        return world

    def inputs(self, step, weights, kind):
        w = step.world
        commit = [1 + C._seed(w.seed, "commit", r) % w.rpr for r in step.order] + [
            0
        ] * step.pad
        return {
            "hidden": step.input("dkv_hidden", S.HIDDEN, kind, 2.0),
            "commit_lens": torch.tensor(commit, dtype=torch.int32, device=w.device),
        }

    def reference(self, case):
        st, w, i = case.step, case.weights, case.inputs
        loc_2d = st.out_cache_loc.view(st.reqs, st.world.rpr)
        S.draft_kv_write(
            i["hidden"],
            w.hidden_norm,
            w.layers,
            w.rope,
            st.positions,
            loc_2d,
            i["commit_lens"],
            case.state,
        )
        return {}


SEGMENTS = {
    seg.name: seg
    for seg in [
        *(Linear(s) for s in S.FP8_LINEARS),
        AddNorm(),
        Norm0(),
        Front(),
        AttnFront(True),
        AttnFront(False),
        Select(),
        Sparse(),
        AttnCore(),
        AttnHalf(True),
        AttnHalf(False),
        Window(),
        Router(),
        Experts(),
        Swiglu("shared", S.INTER),
        Swiglu("dense", S.DENSE_INTER),
        Mlp("shared"),
        Mlp("dense"),
        DraftKv(),
    ]
}
