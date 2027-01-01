# SPDX-License-Identifier: Apache-2.0
"""Candidates that are wrong on purpose, for the check of ``check_gfx942.py``: each is
SGLang's own op with one thing changed, and each names the record that must fail on it
(``REJECTED_BY``). A check run that lets one of them pass does not check what it says.

``order``    an FP8 linear with two K blocks of the weight and of the activation
             exchanged: the same products, summed in another order of the blocks.
             Within any bound of SGLang's output; not its bytes on the ``cancel`` rows.
``group``    an FP8 linear whose GEMM reads the activation scale of the neighbouring
             1 x 128 group.
``tie``      a block selection that breaks a tie of scores at the cut of 16 towards the
             higher block ids (SGLang keeps the lower).
``rowdep``   any segment: the first row of a step of more than one request moved by
             one representable value. Within a bound; not row independent.
``nocache``  a front stage that writes K and V but not the index K.
``narrow``   any segment: the rows of the first request only (a launch built for
             another width than the step).
``baked``    any segment: inside a graph capture nothing is launched and the outputs
             of the last eager call are handed back (a launch that fixed a value of
             the step at capture: the replay does not follow the buffers).
``stale``    any segment: SGLang's outputs in buffers of its own, the same at every
             call of a width, and inside a graph capture nothing launched (``baked``
             behind an adapter that hands back the launch's buffers: a replay leaves
             them as the last call wrote them). Caught because the check copies what
             the replay left before it calls the candidate again: the replay and the
             eager call would else be one buffer.
``padleak``  any segment: the first row moved by one representable value when the
             step has a padding request (a padding row that reaches a real row).
``unsteady`` any segment: SGLang's outputs in buffers of its own, the same at every
             call of a width, and every second call one representable value off (a
             launch that does not repeat itself, behind an adapter that hands back
             the launch's buffers). Caught because the check copies what a call
             returned: the two calls would else be one buffer.
``coarse``   SGLang's output with the last bit of every bf16 cleared (a stage that
             loses a bit more than SGLang does): not its bytes, and under the exact
             statement (``--criterion o=exact``) less exact than SGLang, which the
             record ``@exact`` of that statement fails on.
``best``     the sparse attention, the routed experts: the exact value (f64) rounded
             once (a stage that is as exact as a stage can be). Within the exact
             statement; not SGLang's bytes.
``pick``     the routed experts: one of row 0's four products one f32 step off, where
             the four still add and round to SGLang's bf16. ``out`` is SGLang's bytes;
             the products (``y``, which this candidate shows) are not.
``logit``    the router: one score one f32 step off, and SGLang's gate on those
             scores. Within the exact sum's bound (``--criterion logits=sum``); not
             SGLang's bytes.
``eatnan``   any segment: SGLang's outputs with every NaN and Inf made 0 (a stage that
             smooths an input that is not finite over).
``morenan``  any segment: when SGLang's output holds a NaN or an Inf, the first element
             that is finite turns NaN too (a stage that spreads one).
``seelate``  the sparse attention: a row turns NaN when a key or a value its request
             holds at a later row's position is not finite (a kernel that loads what
             a row does not see, and masks the score afterwards).
``nodeno``   the window attention: a (row, head) whose output is all zeros turns NaN
             (a kernel that divides by the sum of P where it is 0: a row whose scores
             are all -inf).
"""

import gfx942_stock as S
import torch

REJECTED_BY = {
    "order": "compare|",
    "group": "compare|",
    "tie": "compare|",
    "rowdep": "rows|",
    "nocache": "|state:idx_k",
    "narrow": "compare|",
    "baked": "graph|",
    "stale": "graph|",
    "padleak": "pad|",
    "unsteady": "twice|",
    "coarse": "compare|",
    "best": "compare|",
    "pick": "|y",
    "logit": "|logits",
    "eatnan": "special|",
    "morenan": "special|",
    "seelate": "special|",
    "nodeno": "special|",
}


def _bump(t: torch.Tensor) -> None:
    """Move the first element of ``t`` to the next representable value, in place."""
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
        t.element_size()
    ]
    flat = t.view(ints).view(-1)
    flat[0] += 1


def build(name: str, segment):
    """The negative control ``name`` for ``segment``: ``fn(case) -> outputs``, with a
    ``prepare(weights)`` where it needs the segment's weights."""
    ref = segment.reference

    if name == "order":
        state = {}

        def prepare(weights):
            nb = weights.k // 128
            a, b = weights.twins[1], nb - 1  # the second twin goes last
            assert a != b
            state["lin"], state["swap"] = S.swapped_fp8_linear(weights, a, b), (a, b)

        def fn(case):
            x = S.swap_columns(case.inputs["x"], *state["swap"])
            return {"out": S.fp8_linear(state["lin"], x)}

        fn.prepare = prepare
        return fn

    if name == "group":

        def fn(case):
            q, xs = S.act_quant(case.inputs["x"])
            return {
                "out": S.fp8_gemm(
                    case.weights, q, torch.roll(xs, 1, dims=1).contiguous()
                )
            }

        return fn

    if name == "tie":

        def fn(case):
            topk = ref(case)["topk_idx"].clone()
            tied_of = case.extra.get("tied", {})
            for place, req in enumerate(case.step.order):
                tied = torch.tensor(
                    tied_of.get(req, []), device=topk.device, dtype=topk.dtype
                )
                if tied.numel() == 0:
                    continue
                for row in range(*case.step.rows_of(place).indices(case.rows)):
                    ids = topk[row]
                    held = torch.isin(ids, tied)
                    n = int(held.sum())
                    if 0 < n < tied.numel():
                        keep = ids[~held & (ids >= 0)]
                        new = torch.cat([keep, tied[-n:]]).sort().values
                        topk[row, : new.numel()] = new
            return {"topk_idx": topk}

        return fn

    if name == "rowdep":

        def fn(case):
            out = {k: v.clone() for k, v in ref(case).items()}
            if case.step.reqs > 1:
                _bump(next(iter(out.values())))
            return out

        return fn

    if name == "nocache":

        def fn(case):
            mine = case.state
            case.state = {k: v.clone() for k, v in mine.items()}
            out = ref(case)
            mine["k"].copy_(case.state["k"])
            mine["v"].copy_(case.state["v"])
            case.state = mine
            return out

        return fn

    if name == "narrow":

        def fn(case):
            return {
                k: v[: case.segment.rows_per_req].contiguous()
                for k, v in ref(case).items()
            }

        return fn

    if name == "baked":
        last = {}

        def fn(case):
            if torch.cuda.is_current_stream_capturing():
                return last[case.rows]
            last[case.rows] = ref(case)
            return last[case.rows]

        return fn

    if name == "stale":
        held = {}

        def fn(case):
            if torch.cuda.is_current_stream_capturing():
                return held[case.rows]
            out = ref(case)
            mine = held.setdefault(case.rows, {k: v.clone() for k, v in out.items()})
            for k, v in out.items():
                mine[k].copy_(v)
            return mine

        return fn

    if name == "padleak":

        def fn(case):
            out = {k: v.clone() for k, v in ref(case).items()}
            if case.step.pad:
                _bump(next(iter(out.values())))
            return out

        return fn

    if name == "unsteady":
        held, calls = {}, [0]

        def fn(case):
            out = ref(case)
            mine = held.setdefault(case.rows, {k: v.clone() for k, v in out.items()})
            for k, v in out.items():
                mine[k].copy_(v)
            calls[0] += 1
            if calls[0] % 2 == 0:
                _bump(next(iter(mine.values())))
            return mine

        return fn

    if name == "pick":

        def fn(case):
            out = {k: v.clone() for k, v in ref(case).items()}
            y = out["y"]
            moved = y[0, 0].clone()
            moved.view(torch.int32).add_(1)

            def rounded(first):
                total = first
                for k in range(1, y.shape[1]):
                    total = total + y[0, k]
                return total.bfloat16().view(torch.int16)

            keeps = (rounded(moved) == rounded(y[0, 0])).nonzero().flatten()
            assert keeps.numel(), "pick: every element of row 0 moves its sum"
            y[0, 0, keeps[0]] = moved[keeps[0]]
            return out

        return fn

    if name == "coarse":

        def fn(case):
            out = {}
            for k, v in ref(case).items():
                bits = v.clone().view(torch.int16)
                bits &= -2
                out[k] = bits.view(v.dtype)
            return out

        return fn

    if name == "best":

        def fn(case):
            out = dict(ref(case))
            name = "o" if "o" in out else "out"
            exact = segment.exact(case).reshape(out[name].shape)
            out[name] = exact.to(out[name].dtype)
            return out

        return fn

    if name == "logit":

        def fn(case):
            logits = ref(case)["logits"].clone()
            _bump(logits)
            ids, weights = S.gate(logits, case.weights.bias)
            return {"logits": logits, "ids": ids, "weights": weights}

        return fn

    if name == "eatnan":

        def fn(case):
            out = {}
            for k, v in ref(case).items():
                if v.is_floating_point():
                    v = torch.where(torch.isfinite(v.float()), v, torch.zeros_like(v))
                out[k] = v
            return out

        return fn

    if name == "morenan":

        def fn(case):
            out = {}
            for k, v in ref(case).items():
                if v.is_floating_point():
                    fin = torch.isfinite(v.float()).reshape(-1)
                    if not bool(fin.all()) and bool(fin.any()):
                        v = v.clone()
                        v.view(-1)[int(fin.nonzero()[0])] = float("nan")
                out[k] = v
            return out

        return fn

    if name == "seelate":

        def fn(case):
            st = case.step
            out = dict(ref(case))
            o = out["o"].clone()
            k, v = case.extra["k"], case.extra["v"]
            for r in range(st.reqs):
                rows = st.rows_of(r)
                end = int(st.row_seq_lens[rows.stop - 1])
                for row in range(rows.start, rows.stop):
                    seen = int(st.row_seq_lens[row])
                    if seen == end:
                        continue
                    slots = st.req_to_token[int(st.row_req[row]), seen:end].long()
                    late = torch.cat([k[slots].float(), v[slots].float()])
                    if not bool(torch.isfinite(late).all()):
                        o[row] = float("nan")
            out["o"] = o
            return out

        return fn

    if name == "nodeno":

        def fn(case):
            out = dict(ref(case))
            o = out["o"].clone()
            heads = o.view(o.shape[0], -1, S.HEAD_DIM)
            dead = (heads.float() == 0).all(dim=2)
            heads[dead] = float("nan")
            out["o"] = o
            return out

        return fn

    raise KeyError(f"no negative control {name!r}: {sorted(REJECTED_BY)}")
