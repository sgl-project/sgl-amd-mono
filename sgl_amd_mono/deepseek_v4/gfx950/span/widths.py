# SPDX-License-Identifier: Apache-2.0
"""What a step's row count selects in the span template.

The row count is a build parameter of every launch of this template (``span_plan.BuildKey.rows`` = requests a
step x tokens a request; a DSpark draft stage runs requests x 6 rows). The launches were tuned at one request a
step (7 rows, the draft's 6) and at two (14 rows, the draft's 12). Most of the template is the same code at
either count. Where the two counts are arranged differently, the choice is made on ``wide(rows)``, at trace
time, so each arrangement is written once and a kernel of one row count never holds the other's code.

Plain Python: no FlyDSL at import.
"""

# the requests a step the template's launches are built for (7 rows a request, a draft stage's 6); the glue
# and the draft's host read it here, so the request counts served are said once
BATCHES = (1, 2)
# rows: up to here the arrangement tuned at one request a step; above it the one tuned at two
NARROW_MAX = 7


def wide(rows: int) -> bool:
    """True from ``NARROW_MAX + 1`` rows: the arrangement tuned at two requests a step."""
    return int(rows) > NARROW_MAX
