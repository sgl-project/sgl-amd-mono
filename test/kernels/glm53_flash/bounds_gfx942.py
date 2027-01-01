# SPDX-License-Identifier: Apache-2.0
"""The bounds of ``check_layer_gfx942.py``'s checks on what a launch computes that
no entry of the spec's ``NUMERICS`` covers.

All but the last are bounds on a row's distance from its reference, relative to the
reference's row (the package's ``check._by_row``). Against SGLang a launch rounds
apart in the order of a sum and in the last place of an exp or of a reciprocal
square root, a value here and there, so a row is judged and not a count of equal
values; against an f32 reference a bound on the rows together would let one row
carry the others' share. The last is a bound on a single value.

The rule is one: a bound is 3x the largest value its check has measured, rounded up
to two significant digits, row by row or as one number as the check is built. For
the KDA step and the boundaries the measurement is over the launches a server builds
(``kda`` under expert parallel with expert-major stages and ``dense`` on
AITER-shuffled weights, verify 6, at 6 and at 12 rows; for the boundaries also
``ffn``), each on the three draws of the inputs and the state a run of the check
takes; for the others, over the kernel tests' commands of the check at 6 and at 12
rows.

None: no measurement stands behind the name yet. Its check prints the value it
would judge and fails (for a row bound: ``judge_rows``)."""

import math

# ``--check-moe``: a MoE launch's output against the f32 MoE that quantizes its FFN
# input and mid as the launch does, on the launch's own FFN input, slots and route
# weights. The negative controls must be past it
MOE_X_ROW_REL = 7.3e-3

# ``--check-dense``: a dense launch's MLP output against an f32 MLP on the launch's
# own FFN input (the rows together are held to the spec's ``dense.x_vs_fp32.rel``)
DENSE_X_ROW_REL = 1.3e-2

# ``--check-head``: the tail's logits against the torch tail that rounds where
# SGLang's does (the rows together are held to the spec's ``head.logits.rel``)
HEAD_ROW_REL = 1.7e-4

# ``--check-kda-step``: the head outputs of a launch's KDA step against SGLang's whole
# step (conv, recurrence, gated output norm) on the launch's own projections and the
# same committed state
KDA_STEP_ROW_REL = 7.1e-4

# ``--check-boundary``: what a launch hands over at each mHC boundary against
# SGLang's layer on the launch's own values there
BOUNDARY_ROW_REL = {
    # 1. the previous layer's post, owed at entry: the streams after it
    "rnew_a": 1.9e-4,
    # 2. the attention input: the normed row, the attention's post and comb
    "a_in": 4.2e-4,
    "post_a": 1.1e-6,
    "comb_a": 9.7e-7,
    # 3. the FFN boundary: the streams after the attention's post, the normed FFN
    # input, the FFN's post and comb
    "rnew": 1.9e-4,
    "a": 7.3e-4,
    "post": 1.5e-6,
    "comb": 1.2e-6,
}

# ``--check-saturated``: in a still channel that decays, a value of the recurrent
# state a launch wrote against the committed value times SGLang's decay a step,
# relative to it (one number: the largest over the values)
STILL_DECAY_REL = 2.2e-5


def judge_rows(what: str, name: str, rows: list, bound) -> bool:
    """Print the largest of a value's row-wise distances ``rows`` and judge them
    against ``bound``: True when every row is finite and at most the bound. With no
    bound (None) the line says so and the answer is False."""
    at = max(
        range(len(rows)),
        key=lambda i: rows[i] if math.isfinite(rows[i]) else math.inf,
    )
    worst = f"its largest row {rows[at]:.3e} (row {at} of {len(rows)})"
    if bound is None:
        print(
            f"{what}: {name}: {worst}; NOT JUDGED: no bound is set for it "
            "(bounds_gfx942.py), and the check fails",
            flush=True,
        )
        return False
    ok = all(math.isfinite(v) and v <= bound for v in rows)
    print(f"{what}: {name}: {worst}, the bound {bound:g}: within {ok}", flush=True)
    return ok
