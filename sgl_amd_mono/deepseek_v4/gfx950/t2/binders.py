# SPDX-License-Identifier: Apache-2.0
"""The t2 template's binder registry (batch 2): group name -> binder, for the span host ``t2/layer_host.py`` builds
(``span_host.SpanHost(..., binders=BINDERS)``).

t1 and t2 name their groups alike (``bnda``, ``fronta``, ``frontb``, ``compp``, ``compt``...); the glue's global
``span_host.BINDERS`` holds t1's. A t2 group module registers here, so that a t2 binder never replaces t1's (nor the
other way round) whichever template builds first (the batches' code is kept apart).
"""

BINDERS: dict = {}


def register_binder(group_name: str, binder) -> None:
    BINDERS[group_name] = binder
