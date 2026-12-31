# SPDX-License-Identifier: Apache-2.0
"""The span hosts for the glue (``layer_launch.host_build``): ``build(key)`` for a ``pre`` or a ``post`` key, at
the key's row count (the requests a step x the tokens a request). The row count selects the arrangement
(``widths.wide``):

- up to ``widths.NARROW_MAX`` rows (one request a step) both launches are the template's assembler
  (``assembler.build_span``) with the groups and binders the group modules register (``span_host.SpanHost``); a
  ``post`` key that says ``next_pre`` is the cross-layer launch (the layer's post and the next layer's pre in one
  launch, ``cross_layer_host.py``);
- above it (two requests a step) ``pre`` is assembled likewise, from the pre modules' groups for that row count,
  and ``post`` is one launch written by hand (``post_launch.py``, behind ``post_host.PostHost``).

A span whose groups or binders are not all here raises NotImplementedError, and its layers keep SGLang's
forward (the build log says which). What a row count does not build by design raises it too, and is said ahead
of any build by ``builds_first_layer``, ``builds_next_pre`` and ``builds_timeline``: the glue asks the first two
and makes no key for what they refuse (a layer is served with both its launches or not at all).

A group module may export ``fit(groups) -> groups``: the needs of its groups matched to the
producers that run in one launch (a need on a group outside the span dropped -- its data comes
from an earlier launch --, a need on an upstream group inside it added). The span's group list
goes through the ``fit`` of every group module of its arrangement, in ``GROUP_MODULES`` order, before the
assembler places it, the family layout's variants likewise (``pre_boundary.fit``, ``post_groups.fit``).

Plain Python at import (the glue asks this module before it builds anything): the assembler and the group
modules are imported where a host is built."""

from __future__ import annotations

from sgl_amd_mono.deepseek_v4 import span_host

from . import post_host
from .widths import NARROW_MAX, wide

# the group modules: each ``register()``s its groups (span_plan.register) and its binders
# (span_host.register_binder), once a process, for every row count (a factory and a binder take the key).
# ``pre`` is assembled from these at every row count ...
PRE_MODULES = ("pre_boundary", "pre_front", "pre_compressor")
# ... and ``post`` from these, up to ``NARROW_MAX`` rows (above it ``post`` has no groups: ``post_host``)
POST_MODULES = (
    "post_groups",
    # binders for post's groups that post's module does not register (post's own win)
    "post_binders",
)
GROUP_MODULES = PRE_MODULES + POST_MODULES
_REGISTERED: list = []  # the modules registered so far, in GROUP_MODULES order


def builds_first_layer(rows: int) -> bool:
    """Whether ``pre`` is built for the model's first layer (its boundary A is hc_pre alone) at ``rows``."""
    return not wide(rows)


def builds_next_pre(rows: int) -> bool:
    """Whether the cross-layer launch is built at ``rows`` (a ``post`` key with ``next_pre``: the layer's post
    and the next layer's pre in one launch, ``cross_layer_host.py``). Every such launch carries the cross-rank
    variant check in the launch itself (the group ``cross_layer_groups.VARIANT``): no key and no environment
    variable builds one without it."""
    return not wide(rows)


def builds_timeline(rows: int) -> bool:
    """Whether the launches have a timeline build at ``rows``."""
    return not wide(rows)


def _register(modules=None) -> None:
    """Register the group modules (``GROUP_MODULES``, or ``modules`` of them) that are not registered yet."""
    span_host.register_groups(
        __package__, GROUP_MODULES if modules is None else modules, _REGISTERED
    )


def build(key):
    rows = int(key.batch) * int(key.tokens)
    if wide(rows):
        return _build_wide(key, rows)
    if getattr(key, "next_pre", False):
        from . import cross_layer_host

        return cross_layer_host.build(key)
    layer, LA, LR = span_host.assembler_of(__package__)
    lo, hi = key.span
    for seg in ("index", "attn"):
        if lo <= LA.SEG[seg] <= hi:
            # SGLang's indexer and sparse attention run between a layer's pre and post launches
            raise NotImplementedError(
                f"the span template has no launch over the {seg} segment ({key.preset})"
            )
    _register()
    return span_host.SpanHost(key, build_span=fitted(layer, LA), LA=LA, LR=LR)


def _build_wide(key, rows: int):
    """``build`` above ``NARROW_MAX`` rows: ``post`` the launch written by hand, ``pre`` assembled from the pre
    modules' groups; NotImplementedError for what the arrangement does not build."""
    if rows != post_host.ROWS:
        raise NotImplementedError(
            f"above {NARROW_MAX} rows the span template builds {post_host.ROWS} rows, not {rows}"
        )
    if int(key.tp) != post_host.TP:
        raise NotImplementedError(
            f"the launches of {rows} rows are built for TP{post_host.TP}, not TP{int(key.tp)}"
        )
    if getattr(key, "next_pre", False):
        raise NotImplementedError(
            f"no post launch with the next layer's pre at {rows} rows"
        )
    if key.timeline:
        raise NotImplementedError(f"no timeline build at {rows} rows")
    if key.preset == "post":
        return post_host.PostHost(key)
    if key.preset != "pre":
        raise NotImplementedError(f"no {key.preset} launch at {rows} rows")
    if key.first:
        raise NotImplementedError(
            f"no pre launch of the model's first layer at {rows} rows"
        )
    layer, LA, LR = span_host.assembler_of(__package__)
    _register(PRE_MODULES)
    return span_host.SpanHost(
        key, build_span=fitted(layer, LA, PRE_MODULES), LA=LA, LR=LR
    )


def fitted(layer, LA, modules=None):
    """``layer.build_span`` with the ``fit`` of the registered group modules, or of ``modules`` alone
    (span_host.fitted)."""
    names = _REGISTERED if modules is None else list(modules)
    return span_host.fitted(layer, LA, span_host.group_fits(__package__, names))
