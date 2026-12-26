# SPDX-License-Identifier: Apache-2.0
"""The verdicts of the MiniMax-M3.1 gfx942 checks (``check_gfx942.py``): how two
tensors are compared, what a run must have compared to pass, and the recorded digests.

A comparison is a criterion on (got, want): ``Bytes`` (the same bytes, a NaN equal to
the same NaN; what a stage declared bitwise, a cache write and a block selection take),
``Bound`` (cosine and relative L2 error), ``Within`` (every element within a given
slack of an exact value: what a stage that differs only in reduction order takes) or
``Where`` (NaN and the infinities at the same elements: what holds a stage with a
tolerance on inputs that are not finite).
Every comparison is a record of a ``Ledger`` with the shape and the row count of the
tensors it read. A run passes when it has at least one passing record, no failing one,
and a passing record for every key it announced before it ran (``expect``): a run that
compared nothing, or fewer shapes than it was asked for, fails.
"""

import hashlib
import json
import os
import sys

import torch

_INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bit for bit: a NaN equals the same NaN, and -0.0 does not equal 0.0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(as_bytes(a), as_bytes(b)))


def _as_ints(t: torch.Tensor) -> torch.Tensor:
    """The elements as integers of their own width, shaped as ``t``."""
    return t.detach().contiguous().view(_INT_OF_SIZE[t.element_size()])


def bf16_steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many representable bf16 values apart two bf16 tensors are, per element (the
    sign-magnitude bits as integers; a NaN is as far as its bits say)."""
    assert a.dtype == b.dtype == torch.bfloat16

    def signed(t):
        bits = _as_ints(t).to(torch.int32)
        mag = bits & 0x7FFF
        return torch.where(bits < 0, -mag, mag)

    return (signed(a) - signed(b)).abs()


def byte_diff(got: torch.Tensor, want: torch.Tensor) -> dict:
    """Where two tensors of one shape and dtype differ: the element count, how many
    differ, the first differing index, and the leading-dimension rows that differ."""
    d = _as_ints(got) != _as_ints(want)
    out = {"elements": d.numel(), "differing": int(d.sum())}
    if out["differing"]:
        flat = d.reshape(-1).nonzero()[0].item()
        out["first"] = tuple(
            int(i) for i in torch.unravel_index(torch.tensor(flat), d.shape)
        )
        if d.dim() >= 1:
            rows = d.reshape(d.shape[0], -1).any(1).nonzero().flatten().tolist()
            out["rows"] = rows[:16]
        if got.dtype == torch.bfloat16:
            steps = bf16_steps(got, want)
            out["max_bf16_steps"] = int(steps.max())
    return out


def metrics(got: torch.Tensor, want: torch.Tensor) -> dict:
    """Cosine, relative L2 error and largest absolute error, in f64 (NaN when either
    tensor is not finite)."""
    g, w = got.detach().double().flatten(), want.detach().double().flatten()
    if not (torch.isfinite(g).all() and torch.isfinite(w).all()):
        nan = float("nan")
        return {"cos": nan, "rel": nan, "max_abs": nan}
    wn, gn = w.norm().item(), g.norm().item()
    if wn == 0.0 or gn == 0.0:
        same = wn == gn
        return {
            "cos": 1.0 if same else 0.0,
            "rel": 0.0 if same else float("inf"),
            "max_abs": (g - w).abs().max().item() if g.numel() else 0.0,
        }
    return {
        "cos": (torch.dot(g, w) / (gn * wn)).item(),
        "rel": ((g - w).norm() / wn).item(),
        "max_abs": (g - w).abs().max().item(),
    }


def classes(t: torch.Tensor) -> torch.Tensor:
    """0 for a finite element, 1 a NaN, 2 +Inf, 3 -Inf (int8, shaped as ``t``; all 0
    for a tensor that is not floating point)."""
    if not t.is_floating_point():
        return torch.zeros(t.shape, dtype=torch.int8, device=t.device)
    f = t.detach().float() if t.dtype == torch.bfloat16 else t.detach()
    return (
        torch.isnan(f).to(torch.int8)
        + 2 * torch.isposinf(f).to(torch.int8)
        + 3 * torch.isneginf(f).to(torch.int8)
    )


class Where:
    """NaN, +Inf and -Inf at the same elements as SGLang's: what
    a stage with a declared tolerance is held to on inputs that are not finite. A value
    that is finite where SGLang's is not was smoothed over; one that is not finite
    where SGLang's is was made up."""

    name = "where"

    def judge(self, got, want):
        if got.shape != want.shape:
            return False, f"shape {tuple(got.shape)} vs {tuple(want.shape)}", "form"
        cg, cw = classes(got), classes(want)
        d = cg != cw
        n = int(d.sum())
        has = f"SGLang's holds NaN {int((cw == 1).sum())}, +Inf {int((cw == 2).sum())}, -Inf {int((cw == 3).sum())}"
        if n == 0:
            return True, f"compared={d.numel()} differing=0; {has}", "content"
        lost, added = int((d & (cg == 0)).sum()), int((d & (cw == 0)).sum())
        flat = d.reshape(-1).nonzero()[0].item()
        first = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), d.shape))
        return (
            False,
            (
                f"compared={d.numel()} differing={n} (finite where SGLang's is not: {lost}; not finite where SGLang's is: {added}; "
                f"a NaN for an Inf or the other sign: {n - lost - added}) first={first}; {has}"
            ),
            "content",
        )

    def __repr__(self):
        return "where"


class Bytes:
    """The same shape, dtype and bytes. ``any_nan``: a NaN stands for a NaN of any
    sign and payload (a stage declared bitwise on finite values, on inputs that are
    not: an infinity is still its own bytes)."""

    name = "bytes"

    def __init__(self, any_nan: bool = False):
        self.any_nan = any_nan

    def judge(self, got, want):
        if got.shape != want.shape or got.dtype != want.dtype:
            return (
                False,
                f"shape/dtype {tuple(got.shape)} {got.dtype} vs {tuple(want.shape)} {want.dtype}",
                "form",
            )
        d = byte_diff(got, want)
        if d["differing"] == 0:
            return True, f"compared={d['elements']} differing=0", "content"
        if self.any_nan and got.is_floating_point():
            both = (classes(got) == 1) & (classes(want) == 1)
            other = (_as_ints(got) != _as_ints(want)) & ~both
            if not other.any():
                return (
                    True,
                    f"compared={d['elements']} differing=0 (and {d['differing']} NaN for a NaN of other bits)",
                    "content",
                )
        more = "".join(
            f" {k}={d[k]}" for k in ("first", "rows", "max_bf16_steps") if k in d
        )
        if got.is_floating_point():
            # a NaN where SGLang has a NaN of other bits (sign, payload) is told apart
            # from a value that is another one
            both = (
                (classes(got) == 1)
                & (classes(want) == 1)
                & (_as_ints(got) != _as_ints(want))
            )
            if both.any():
                more += f" nan_for_a_nan_of_other_bits={int(both.sum())}"
        return (
            False,
            f"compared={d['elements']} differing={d['differing']}{more}",
            "content",
        )

    def __repr__(self):
        return "bytes(a NaN for any NaN)" if self.any_nan else "bytes"


class Bound:
    """Cosine at least ``cos_min`` and relative L2 error at most ``rel_max``, both
    tensors finite. Never the criterion of a value declared bitwise."""

    name = "bound"

    def __init__(self, cos_min: float, rel_max: float):
        self.cos_min, self.rel_max = float(cos_min), float(rel_max)

    def judge(self, got, want):
        if got.shape != want.shape:
            return False, f"shape {tuple(got.shape)} vs {tuple(want.shape)}", "form"
        m = metrics(got, want)
        ok = m["cos"] >= self.cos_min and m["rel"] <= self.rel_max  # a NaN fails both
        return (
            ok,
            f"cos={m['cos']:.9f} rel={m['rel']:.3e} max_abs={m['max_abs']:.3e} (need cos>={self.cos_min} rel<={self.rel_max})",
            "content",
        )

    def __repr__(self):
        return f"bound:{self.cos_min}:{self.rel_max}"


class HeadCos:
    """Cosine at least ``cos_min`` for every (row, head): the trailing dimension in
    groups of ``head`` columns, both tensors finite. What an attention stage that
    changes the order of its sums declares; a head that is wrong cannot hide behind
    the others."""

    name = "headcos"

    def __init__(self, cos_min: float, head: int = 128):
        self.cos_min, self.head = float(cos_min), int(head)

    def judge(self, got, want):
        if got.shape != want.shape:
            return False, f"shape {tuple(got.shape)} vs {tuple(want.shape)}", "form"
        g = got.detach().double().reshape(got.shape[0], -1, self.head)
        w = want.detach().double().reshape(want.shape[0], -1, self.head)
        if not (torch.isfinite(g).all() and torch.isfinite(w).all()):
            return False, "not finite", "content"
        gn, wn = g.norm(dim=-1), w.norm(dim=-1)
        cos = (g * w).sum(-1) / (gn * wn).clamp_min(1e-300)
        cos = torch.where((gn == 0) & (wn == 0), torch.ones_like(cos), cos)
        low = float(cos.min())
        bad = int((cos < self.cos_min).sum())
        rel = float((g - w).norm() / w.norm().clamp_min(1e-300))
        same = float((_as_ints(got) == _as_ints(want)).double().mean())
        return (
            bad == 0,
            f"min cos over {cos.numel()} (row, head) = {low:.9f} (need >= {self.cos_min}), below: {bad}; rel={rel:.3e}; identical elements {100 * same:.1f}%",
            "content",
        )

    def __repr__(self):
        return f"headcos:{self.cos_min}"


class Within:
    """Every element of ``got`` within ``slack`` plus half its own unit in the last
    place of ``exact`` (f64 tensors of got's shape): the bound of a value that is the
    exact one up to the roundings ``slack`` accounts for and its final rounding."""

    name = "within"

    def __init__(
        self, exact: torch.Tensor, slack: torch.Tensor, mantissa_bits: int = 8
    ):
        self.exact, self.slack, self.bits = exact, slack, mantissa_bits

    def judge(self, got, want=None):
        g = got.detach().double()
        if g.shape != self.exact.shape:
            return False, f"shape {tuple(g.shape)} vs {tuple(self.exact.shape)}", "form"
        half_ulp = torch.ldexp(
            torch.ones_like(g), torch.frexp(g).exponent - (self.bits + 1)
        ) * (g != 0)
        miss = (
            (g - self.exact).abs().le(self.slack + half_ulp).logical_not()
        )  # a NaN misses
        n = int(miss.sum())
        return n == 0, f"compared={g.numel()} outside={n}", "content"

    def __repr__(self):
        return "within"


def parse_criterion(text: str):
    """``bytes``, ``bound:<cos_min>:<rel_max>`` or ``headcos:<cos_min>``."""
    if text == "bytes":
        return Bytes()
    kind, _, rest = text.partition(":")
    if kind == "bound":
        cos_min, _, rel_max = rest.partition(":")
        return Bound(float(cos_min), float(rel_max))
    if kind == "headcos":
        return HeadCos(float(rest))
    raise ValueError(
        f"criterion {text!r}: bytes, bound:<cos_min>:<rel_max> or headcos:<cos_min>"
    )


def _rows(t: torch.Tensor) -> int:
    return int(t.shape[0]) if t.dim() else 1


class Ledger:
    """The records of one run and its verdict."""

    def __init__(self, title: str = "", out=None):
        self.title = title
        self.records = []
        self.expected = {}  # key -> rows the record must have read (or None)
        self.out = out if out is not None else sys.stdout

    def _say(self, line: str) -> None:
        print(line, file=self.out, flush=True)

    def expect(self, key: str, rows=None) -> None:
        """Announce a record the run must end with: one passing record of this key
        (which read ``rows`` rows, when given)."""
        self.expected[key] = rows

    def _add(self, key, status, kind, rows, shape, dtype, criterion, detail):
        rec = {
            "key": key,
            "status": status,
            "kind": kind,
            "rows": rows,
            "shape": shape,
            "dtype": dtype,
            "criterion": criterion,
            "detail": detail,
        }
        self.records.append(rec)
        form = f"rows={rows} shape={shape} dtype={dtype} " if shape is not None else ""
        self._say(f"CHECK {status} {key} {form}criterion={criterion} {detail}".rstrip())
        return status == "PASS"

    def compare(self, key: str, got, want, criterion) -> bool:
        """One comparison of ``got`` with ``want`` (None for a criterion that holds its
        own reference). Tensors only: a missing tensor is a failed record."""
        if not isinstance(got, torch.Tensor) or (
            want is not None and not isinstance(want, torch.Tensor)
        ):
            return self._add(
                key,
                "FAIL",
                "form",
                None,
                None,
                None,
                repr(criterion),
                f"not a tensor: got {type(got).__name__}, want {type(want).__name__}",
            )
        ok, detail, kind = criterion.judge(got, want)
        return self._add(
            key,
            "PASS" if ok else "FAIL",
            kind,
            _rows(got),
            tuple(got.shape),
            str(got.dtype).replace("torch.", ""),
            repr(criterion),
            detail,
        )

    def claim(self, key: str, ok: bool, detail: str, rows=None, shape=None) -> bool:
        """A record that is not a tensor comparison (an error word, a budget, a count)."""
        return self._add(
            key, "PASS" if ok else "FAIL", "claim", rows, shape, None, "claim", detail
        )

    def error(self, key: str, detail: str) -> bool:
        """Something that kept a comparison from running: never a pass."""
        return self._add(key, "FAIL", "error", None, None, None, "ran", detail)

    def note(self, text: str) -> None:
        """A line for the reader that is no record (a measurement, a shape)."""
        self._say(f"CHECK NOTE {text}")

    def failed(self):
        return [r for r in self.records if r["status"] != "PASS"]

    def missing(self):
        """Announced keys with no passing record, or one that read other rows."""
        out = []
        for key, rows in self.expected.items():
            recs = [
                r for r in self.records if r["key"] == key and r["status"] == "PASS"
            ]
            if not recs:
                out.append(f"{key}: no passing record")
            elif rows is not None and any(r["rows"] != rows for r in recs):
                got = sorted({r["rows"] for r in recs if r["rows"] != rows}, key=str)
                out.append(f"{key}: read {got} rows, announced {rows}")
        return out

    def passed(self) -> bool:
        ok = [r for r in self.records if r["status"] == "PASS"]
        return bool(ok) and not self.failed() and not self.missing()

    def verdict(self) -> bool:
        """Print the summary and return whether the run passed."""
        ok = [r for r in self.records if r["status"] == "PASS"]
        bad, missing = self.failed(), self.missing()
        rows = sorted({r["rows"] for r in self.records if r["rows"] is not None})
        for m in missing:
            self._say(f"CHECK MISSING {m}")
        if not self.records:
            self._say("CHECK NOTE nothing was compared")
        passed = self.passed()
        self._say(
            f"CHECK VERDICT {'PASS' if passed else 'FAIL'} {self.title}: {len(ok)} passed, "
            f"{len(bad)} failed, {len(missing)} missing; rows compared {rows}"
        )
        return passed


def digest(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's dtype, shape and bytes."""
    h = hashlib.sha256()
    h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(as_bytes(t).cpu().numpy().tobytes())
    return h.hexdigest()


class Digests:
    """A table of recorded output digests, ``{key: sha256}``, with the environment it
    was recorded in. ``record`` adds keys (one already there must match); ``verify``
    requires every key to be there and to match, in the recorded environment: digests
    recorded under another compiler or image are another version's bytes."""

    def __init__(self, path: str, mode: str, env: dict):
        assert mode in ("record", "verify")
        self.path, self.mode, self.env = path, mode, dict(env)
        self.table, self.recorded_env = {}, None
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            self.table, self.recorded_env = data["digests"], data["env"]
        self.dirty = False

    def check(self, ledger: Ledger, key: str, t: torch.Tensor) -> bool:
        got = digest(t)
        rows, shape = _rows(t), tuple(t.shape)
        name = f"digest:{key}"
        if self.recorded_env is not None and self.recorded_env != self.env:
            return ledger.claim(
                name,
                False,
                f"recorded in {self.recorded_env}, this run is {self.env}: record again",
                rows,
                shape,
            )
        if key in self.table:
            same = self.table[key] == got
            return ledger.claim(
                name,
                same,
                f"{'equals' if same else 'DIFFERS from'} the recorded {self.table[key][:16]} (got {got[:16]})",
                rows,
                shape,
            )
        if self.mode == "verify":
            return ledger.claim(
                name, False, f"not recorded in {self.path}", rows, shape
            )
        self.table[key] = got
        self.dirty = True
        return ledger.claim(name, True, f"recorded {got[:16]}", rows, shape)

    def save(self) -> None:
        if not self.dirty:
            return
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as f:
            json.dump(
                {"env": self.env, "digests": self.table}, f, indent=1, sort_keys=True
            )
            f.write("\n")
        os.replace(tmp, self.path)
        self.dirty = False
