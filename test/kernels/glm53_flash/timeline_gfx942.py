# SPDX-License-Identifier: Apache-2.0
"""The stage marks of a timeline build of the GLM-5.3-Flash gfx942 launch
(``FlashBuild.timeline``; ``check_layer_gfx942.py --timeline``), read on the CPU.

A timeline build keeps, a (launch of the step, CTA), a row of int64 clock ticks (the
device's 100 MHz counter): word ``i`` is the tick at which thread 0 of the CTA took
mark ``layout.TL_MARKS[i]``. A stage's mark is taken by every CTA as it leaves the
stage, an ``_in`` mark by a CTA whose task there got its inputs. A launch stores a
CTA's row as it ends: the word of a mark the CTA did not take is 0 (a tick before
the CTA's ``entry`` of this launch reads the same: not taken), and a row no launch
stored is zeros throughout, its ``entry`` too (``took_end``).

``reduce`` turns the rows of many launches of one shape into, a mark: how many CTAs
took it, when the first, the median and the last of them did (microseconds since the
launch's first ``entry``), by how much the last one trails the last CTA of the
previous stage mark (the stage's share of the launch's length: a launch ends with
its last CTA), and how long a CTA spent since its own previous mark. Every number is
a median over the launches. Each GPU has its own counter: rows of different ranks are
never subtracted from each other.

    python timeline_gfx942.py FILE.rank0.pt [FILE.rank1.pt ...]

prints the tables of files ``check_layer_gfx942.py --timeline-out`` saved."""

import sys

import torch

TICK_US = 0.01  # the 100 MHz clock


def relative(ticks: torch.Tensor):
    """``ticks`` int64 [launches, CTAs, marks] -> (microseconds since the launch's
    first entry, float64; whether the CTA took the mark in this launch)."""
    entry = ticks[..., :1]
    taken = (ticks >= entry) & (ticks > 0)
    t0 = entry.amin(dim=-2, keepdim=True)
    return (ticks - t0).double() * TICK_US, taken


def _nanmedian(v: torch.Tensor):
    """The median of the finite values of ``v``, or None when it has none."""
    v = v[torch.isfinite(v)]
    return float(v.median()) if v.numel() else None


def reduce(ticks: torch.Tensor, marks) -> list:
    """One dict a mark that any CTA took: ``name``, ``ctas`` (how many took it),
    ``first`` / ``median`` / ``last`` (when, since the launch's first entry),
    ``span`` (a mark every CTA takes: ``last`` less the previous such mark's
    ``last``; else None), ``own_median`` / ``own_max`` (a CTA's time since its
    previous mark; None for a launch's first mark). Microseconds, medians over the
    launches."""
    ticks = ticks.reshape(-1, ticks.shape[-2], ticks.shape[-1])[..., : len(marks)]
    rel, taken = relative(ticks)
    n_ctas = rel.shape[1]
    inf = float("inf")
    nan = float("nan")
    # each CTA's latest mark before this one
    before = torch.cummax(torch.where(taken, rel, -inf), dim=-1).values
    before = torch.cat([torch.full_like(before[..., :1], -inf), before[..., :-1]], -1)
    own = torch.where(taken & (before > -inf), rel - before, nan)
    rows, edge = [], None
    for m, name in enumerate(marks):
        t = taken[..., m]
        if not bool(t.any()):
            continue
        count = t.sum(-1)
        ran = count > 0
        r = rel[..., m]
        first = torch.where(t, r, inf).amin(-1)
        last = torch.where(t, r, -inf).amax(-1)
        med = torch.nanmedian(torch.where(t, r, nan), dim=-1).values
        every = bool((count[ran] == n_ctas).all())
        span = None
        if every:
            span = _nanmedian(last - edge) if edge is not None else _nanmedian(last)
            edge = last
        own_m = own[..., m]
        rows.append(
            dict(
                name=name,
                ctas=int(count[ran].median()),
                first=_nanmedian(torch.where(ran, first, nan)),
                median=_nanmedian(torch.where(ran, med, nan)),
                last=_nanmedian(torch.where(ran, last, nan)),
                span=span,
                own_median=_nanmedian(torch.nanmedian(own_m, dim=-1).values),
                own_max=_nanmedian(
                    torch.where(torch.isnan(own_m), -inf, own_m)
                    .amax(-1)
                    .masked_fill(~ran, nan)
                ),
            )
        )
    return rows


def ordered(ticks: torch.Tensor, marks) -> bool:
    """Whether every CTA took its marks in the order of ``marks``, in every launch:
    what the kernel's sequence gives (but for a decode launch of 2 rows or fewer,
    whose kda CTA runs its o projection task inside its kda task). A mark out of
    order is a mark in the wrong place, or a row that is not this launch's."""
    ticks = ticks.reshape(-1, ticks.shape[-2], ticks.shape[-1])[..., : len(marks)]
    rel, taken = relative(ticks)
    inf = float("inf")
    before = torch.cummax(torch.where(taken, rel, -inf), dim=-1).values
    before = torch.cat([torch.full_like(before[..., :1], -inf), before[..., :-1]], -1)
    return bool((~taken | (rel >= before)).all())


def took_end(ticks: torch.Tensor, marks) -> bool:
    """Whether every CTA took the launch's last mark, ``end``, in every launch: the
    CTA's ``entry`` is a tick and its ``end`` is not before it. A row no launch
    stored is zeros, and zeros took nothing."""
    entry, end = ticks[..., 0], ticks[..., marks.index("end")]
    return bool(((entry > 0) & (end >= entry)).all())


def lengths(ticks: torch.Tensor, marks) -> torch.Tensor:
    """Each launch's length in microseconds: its first ``entry`` to its last ``end``."""
    ticks = ticks.reshape(-1, ticks.shape[-2], ticks.shape[-1])
    rel, _ = relative(ticks)
    return rel[..., marks.index("end")].amax(-1)


def _f(v) -> str:
    return "      -" if v is None else f"{v:7.1f}"


def table(rows: list) -> str:
    """The marks as text, a line a mark."""
    head = (
        f"{'mark':11s} {'CTAs':>4s} {'first':>7s} {'median':>7s} {'last':>7s} "
        f"{'span':>7s} | a CTA since its previous mark: {'median':>7s} {'max':>7s}"
    )
    lines = [head]
    for r in rows:
        lines.append(
            f"{r['name']:11s} {r['ctas']:4d} {_f(r['first'])} {_f(r['median'])} "
            f"{_f(r['last'])} {_f(r['span'])} |{'':31s}{_f(r['own_median'])} "
            f"{_f(r['own_max'])}"
        )
    return "\n".join(lines)


def spans(rows: list) -> dict:
    """The stage marks' spans by name (they add up to the launch's length)."""
    return {r["name"]: r["span"] for r in rows if r["span"] is not None}


def pack(ticks: torch.Tensor, marks) -> torch.Tensor:
    """``ticks`` as int32 ticks since each launch's first entry, -1 where the CTA did
    not take the mark (what ``--timeline-out`` saves)."""
    ticks = ticks[..., : len(marks)]
    entry = ticks[..., :1]
    taken = (ticks >= entry) & (ticks > 0)
    t0 = entry.amin(dim=-2, keepdim=True)
    return torch.where(taken, ticks - t0, -1).to(torch.int32)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """``pack``'s rows as ticks ``reduce`` reads: every launch starts at tick 1, an
    untaken mark is 0."""
    return torch.where(packed >= 0, packed.long() + 1, 0)


def main(paths) -> int:
    for path in paths:
        saved = torch.load(path, map_location="cpu")
        ticks, marks = unpack(saved["ticks"]), tuple(saved["marks"])
        ln = lengths(ticks, marks)
        print(f"== {path}: {saved.get('what', '')}")
        print(
            f"{ticks.reshape(-1, *ticks.shape[-2:]).shape[0]} launches; a launch's "
            f"first entry to its last end: median {float(ln.median()):.1f} us "
            f"(fastest {float(ln.min()):.1f}, slowest {float(ln.max()):.1f}); every "
            f"CTA's marks in order {ordered(ticks, marks)}"
        )
        print(table(reduce(ticks, marks)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
