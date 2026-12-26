# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the layer launch on gfx942: one compiled kernel and scratch region
per row count of one TP rank, their shared epoch block, the build-time check that
every launch stays resident, and the host's check of every buffer a launch is given.

A kernel reads and writes by its key's shapes, not by the tensors': a buffer smaller
than the key's would be read or written past its end, on the card. So nothing is
launched before the host has held every buffer to the bytes the launch reads or writes
of it (``buffer_bytes``, ``weight_bytes``), on the launch's device."""

from __future__ import annotations

import os
import weakref
from pathlib import Path
from typing import Any

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only

from .layer import (
    EPOCH_WORDS,
    SHARED_WEIGHTS,
    WEIGHTS,
    assert_resident,
    build_layer,
)
from .layout import (
    ATTN_K,
    EXPERTS,
    HIDDEN,
    INTER,
    WIDTHS,
    LayerBuild,
    kernel_name,
    mlp_inter,
    peer_bytes,
    scratch_bytes,
    scratch_layout,
)

# every wait's deadline until the spec sets SGLang's (BuildContext.deadline_s)
DEFAULT_DEADLINE_S = 60.0


def _writable_flydsl_cache() -> None:
    """AITER points FlyDSL at its bundled read-only cache."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


# ---------------------------------------------------------------- what a launch reads
def weight_bytes(key: LayerBuild) -> dict[str, int]:
    """The bytes a launch of ``key`` reads of each of a layer's weights, by its name
    in ``layer.WEIGHTS`` and ``layer.SHARED_WEIGHTS``; a weight it does not read is
    not in it."""
    need = {"norm_w": HIDDEN * 2}
    if key.oproj == "stage":
        need["wo"] = HIDDEN * ATTN_K
        need["wos"] = (HIDDEN // 128) * (ATTN_K // 128) * 4
    if key.router:
        need["router_w"] = EXPERTS * HIDDEN * 2
        need["router_b"] = EXPERTS * 4
    if key.routed:
        need["w13"] = EXPERTS * 2 * INTER * (HIDDEN // 2)
        need["s13"] = EXPERTS * 2 * INTER * (HIDDEN // 32)
        need["w2"] = EXPERTS * HIDDEN * (INTER // 2)
        need["s2"] = EXPERTS * HIDDEN * (INTER // 32)
        need["sig"] = 4 << 16
    if key.shared == "stage":
        inter = mlp_inter(key)
        need["wsu"] = 2 * inter * HIDDEN
        need["wsus"] = (2 * inter // 128) * (HIDDEN // 128) * 4
        need["wsd"] = HIDDEN * inter
        need["wsds"] = (HIDDEN // 128) * (inter // 128) * 4
        need["swt"] = 4 << 16
    return need


def buffer_bytes(key: LayerBuild) -> dict[str, int]:
    """The bytes a launch of ``key`` reads or writes of each of its other buffers, by
    the launch's parameter (``layer.build_layer``); a step tensor it does not read is
    not in it."""
    s = key.rows
    rows = s * HIDDEN * 2
    entries = len(WEIGHTS + (SHARED_WEIGHTS if key.shared == "stage" else ()))
    need = {
        "attn": s * (HIDDEN if key.oproj == "in" else ATTN_K) * 2,
        "res_in": rows,
        "res_out": rows,
        "out": rows,
        "slots": s * 8,
        "wtab": entries * 8,
        "scratch": scratch_bytes(key),
        "sym": peer_bytes(key.tp),
        "peers": key.tp * 8,
        "epoch": EPOCH_WORDS * 4,
    }
    if key.shared == "in":
        need["shared_in"] = rows
    return need


def _on(t: torch.Tensor, device) -> bool:
    """Whether ``t`` is on ``device`` (without an index: any device of its type)."""
    device = torch.device(device)
    return t.device.type == device.type and device.index in (None, t.device.index)


def hold(key: LayerBuild, device, **buffers) -> None:
    """Refuse a launch of ``key`` a buffer (a tensor, by its name in ``buffer_bytes``)
    that is not on ``device``, is not contiguous or holds fewer bytes than the launch
    reads or writes of it. Raises ``ValueError``."""
    need = buffer_bytes(key)
    for name, t in buffers.items():
        have = t.numel() * t.element_size()
        if have < need[name] or not t.is_contiguous() or not _on(t, device):
            raise ValueError(
                f"{kernel_name(key)} reads or writes {need[name]} contiguous bytes of "
                f"{name} on {device}: it holds {have} ({tuple(t.shape)}, {t.dtype}, "
                f"{'contiguous' if t.is_contiguous() else 'not contiguous'}, on "
                f"{t.device})"
            )


# The bytes behind each address of every table ``weight_table`` built, by the table's
# ``id``, next to a weak reference to the table: what its launches are held to.
_HELD: dict[int, tuple] = {}


def held_bytes(wtab: torch.Tensor) -> dict[str, int] | None:
    """The bytes each weight of a table holds, by its name; None for a tensor that
    ``weight_table`` did not build."""
    entry = _HELD.get(id(wtab))
    return entry[1] if entry is not None and entry[0]() is wtab else None


def hold_weights(key: LayerBuild, held: dict[str, int] | None) -> None:
    """Refuse a launch of ``key`` weights (``held_bytes`` of their table) that hold
    fewer bytes than it reads. Raises ``ValueError``."""
    if held is None:
        raise ValueError(
            f"{kernel_name(key)}: its weights are not a table weight_table built, so "
            "the bytes behind their addresses are not known"
        )
    for name, need in weight_bytes(key).items():
        have = held.get(name, 0)
        if have < need:
            raise ValueError(
                f"{kernel_name(key)} reads {need} bytes of {name}, which holds {have}"
            )


def weight_table(
    weights, device: torch.device, shared: bool = False, keys=()
) -> torch.Tensor:
    """A layer's weights as the launch reads them: the address of each of
    ``layer.WEIGHTS`` (attributes of ``weights``) and, with ``shared`` (a launch
    built with the shared expert a stage), of ``layer.SHARED_WEIGHTS``; int64 on the
    device, where every weight must be. The caller keeps the tensors alive.

    A launch is held to the bytes the table's weights hold (``hold_weights``) every
    time it is given the table. ``keys``: launches that will read it, held here."""
    names = WEIGHTS + (SHARED_WEIGHTS if shared else ())
    tensors = [getattr(weights, name) for name in names]
    for name, t in zip(names, tensors):
        if not _on(t, device):
            raise ValueError(f"{name} is on {t.device}: a launch reads it on {device}")
    held = {name: t.numel() * t.element_size() for name, t in zip(names, tensors)}
    for key in keys:
        hold_weights(key, held)
    table = torch.tensor(
        [t.data_ptr() for t in tensors], dtype=torch.int64, device=device
    )
    at = id(table)
    _HELD[at] = (weakref.ref(table, lambda _: _HELD.pop(at, None)), held)
    return table


def hold_step(
    key: LayerBuild, device, attn, residual, wtab, slots, shared_in=None
) -> None:
    """Refuse a launch of ``key`` a step's tensors (``LayerRunner.__call__``'s) that
    are not the key's: a row tensor of another type or shape, a buffer off the device
    or too small (``hold``), weights too small (``hold_weights``). Raises
    ``ValueError``."""
    s = key.rows
    rows = {"attn": (attn, HIDDEN if key.oproj == "in" else ATTN_K)}
    rows["res_in"] = (residual, HIDDEN)
    if key.shared == "in":
        rows["shared_in"] = (shared_in, HIDDEN)
    name = kernel_name(key)
    for what, (t, width) in rows.items():
        if t is None or t.dtype != torch.bfloat16 or tuple(t.shape) != (s, width):
            got = "None" if t is None else f"{t.dtype} {tuple(t.shape)}"
            raise ValueError(f"{name}: {what} is {got}, not bf16 ({s}, {width})")
    for what, t in (("slots", slots), ("wtab", wtab)):
        if t.dtype != torch.int64:
            raise ValueError(f"{name}: {what} is {t.dtype}, not int64")
    hold(key, device, slots=slots, wtab=wtab, **{n: t for n, (t, _) in rows.items()})
    hold_weights(key, held_bytes(wtab))


class LayerRunner:
    """``sym``: this rank's peer buffer, ``layout.peer_bytes(tp)`` bytes that every
    rank maps (``sym_bytes``: the bytes it holds, held to that when given: the
    runner is given its address alone); ``peers``: every rank's, int64 on device.
    The kernels move the epoch on themselves, so every rank that runs the same
    launches agrees on it. Runners on one peer buffer must share ``epoch``: a tag
    repeated over the buffer's lifetime could match a stale pair. ``build``:
    ``LayerBuild``'s fields but the width and the TP size."""

    def __init__(
        self,
        tp: int,
        rank: int,
        sym: int,
        peers: torch.Tensor,
        device: torch.device,
        widths: tuple[int, ...] = WIDTHS,
        epoch: torch.Tensor | None = None,
        sym_bytes: int | None = None,
        **build,
    ) -> None:
        _writable_flydsl_cache()
        self.tp, self.rank, self.sym, self.peers = tp, rank, sym, peers
        self.widths, self.device = widths, device
        fault = guard.fault_injection(rank)
        if fault is not None:
            build = {"fault_site": fault[0], "fault_after": fault[1], **build}
        self.keys = {s: LayerBuild(rows=s, tp=tp, **build) for s in widths}
        if epoch is None:
            epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=device)
        self.epoch = epoch
        # what every width's launch reads and writes but the step's tensors; a
        # launch writes its rank's part of every rank's peer buffer
        if not 0 <= rank < tp:
            raise ValueError(f"rank {rank} of {tp}")
        if peers.dtype != torch.int64 or epoch.dtype != torch.int32:
            raise ValueError(f"peers is {peers.dtype} (int64), epoch {epoch.dtype}")
        if sym_bytes is not None and sym_bytes < peer_bytes(tp):
            raise ValueError(
                f"the peer buffer holds {sym_bytes} bytes: a TP{tp} rank's launches "
                f"write {peer_bytes(tp)}"
            )
        for key in self.keys.values():
            hold(key, device, peers=peers, epoch=epoch)
        self.set_deadline(DEFAULT_DEADLINE_S)
        # the hand-off regions, uncached as the peer buffer is: every CTA reads a
        # line at its home memory, whichever compute unit's cache holds an older one
        self._scratch = {
            s: PeerBuffer(scratch_bytes(key), None, rank, 1, device)
            for s, key in self.keys.items()
        }
        self.scratch = {s: buf.bytes for s, buf in self._scratch.items()}
        for s, key in self.keys.items():
            hold(key, device, scratch=self.scratch[s])
        self._launch = {s: build_layer(key) for s, key in self.keys.items()}
        self._compiled: dict[int, Any] = {}
        # every width's compiled budget (``layout.check_descriptor``) and its
        # driver-reported resident CTAs per CU
        self.budget: dict[int, dict] = {}
        self.residency: dict[int, int] = {}

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline, as the guard block's clock ticks."""
        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def errors(self) -> dict[str, int]:
        """The guard's sticky error words: all zero unless a wait failed."""
        e = self.epoch.cpu()
        return {
            "deadline": int(e[guard.ERR_DEADLINE]),
            "peer": int(e[guard.ERR_PEER]),
            "fault": int(e[guard.ERR_FAULT]),
        }

    def _args(self, s, attn, res_in, res_out, out, slots, shared_in, wtab, mode):
        return (
            attn.data_ptr(),
            res_in.data_ptr(),
            res_out.data_ptr(),
            out.data_ptr(),
            slots.data_ptr(),
            shared_in.data_ptr(),
            wtab.data_ptr(),
            self.scratch[s].data_ptr(),
            self.sym,
            self.peers.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            mode,
            torch.cuda.current_stream(),
        )

    def warm(self, wtab: torch.Tensor, compute_units: int | None = None) -> None:
        """Compile every width and refuse one that would not stay resident (its
        registers and stack are known only once it is compiled); then load it (a
        launch that returns at once). With ``compute_units``, also refuse a width
        whose grid the driver would not keep resident."""
        import flydsl.compiler as flyc

        for key in self.keys.values():
            hold(key, self.device, wtab=wtab)
            hold_weights(key, held_bytes(wtab))
        # the load's launch returns before it reads a step tensor
        dummy = torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device=self.device)
        for s in self.widths:
            name = kernel_name(self.keys[s])
            if s not in self._compiled:
                compile_only(self._launch[s])
                self.budget[s] = assert_resident(self._launch[s], name)
                args = self._args(s, *([dummy] * 6), wtab, 0)
                self._compiled[s] = flyc.compile(self._launch[s], *args)
            if compute_units is not None and s not in self.residency:
                per_cu = self._compiled[s].max_blocks_per_cu()
                self.residency[s] = per_cu
                grid = self.keys[s].grid
                if per_cu * compute_units < grid:
                    raise RuntimeError(
                        f"{name}: {per_cu} resident CTA(s) per CU x "
                        f"{compute_units} CUs < its {grid}-CTA grid"
                    )

    def __call__(
        self,
        attn: torch.Tensor,
        residual: torch.Tensor,
        wtab: torch.Tensor,
        slots: torch.Tensor,
        shared_in: torch.Tensor | None = None,
    ):
        """``attn``: this rank's attention output, o_proj's input (with the o_proj
        inlet: its o_proj partial, [S, HIDDEN]); ``wtab``: the layer's
        ``weight_table``; ``slots``: the step's int64 slot mapping; ``shared_in``:
        with the shared expert's inlet, its output of this rank. A row with a
        negative slot (padding) still runs the seam (its residual output is
        unspecified) but its MoE output is zero. Returns the reduced MoE output
        and the residual after attention. Raises ``ValueError``, before anything
        is launched, for a width that is not built or a tensor that is not the
        width's (``hold_step``)."""
        s = attn.shape[0]
        key = self.keys.get(s)
        if key is None or s not in self._compiled:
            raise ValueError(f"no launch is built and warmed for {s} rows")
        hold_step(key, self.device, attn, residual, wtab, slots, shared_in)
        if key.shared != "in":
            shared_in = residual  # not read
        out = torch.empty_like(residual)
        res_out = torch.empty_like(residual)
        args = self._args(s, attn, residual, res_out, out, slots, shared_in, wtab, 1)
        self._compiled[s](*args)
        return out, res_out

    def weight_table(self, weights) -> torch.Tensor:
        """``weight_table`` of a layer for this runner's launches: every weight held
        here to the bytes they read."""
        keys = tuple(self.keys.values())
        staged = any(key.shared == "stage" for key in keys)
        return weight_table(weights, self.device, staged, keys)

    def region(self, s: int, name: str) -> torch.Tensor:
        """A view of a scratch region of the width's last launch (the tests)."""
        off, nbytes = scratch_layout(self.keys[s])[name]
        return self.scratch[s][off : off + nbytes]

    def logits(self, s: int) -> torch.Tensor:
        """The router's logits of the width's last launch, f32 [s, EXPERTS], as its
        route ranked them: a copy. The launch's are SGLang's ``torch.mm`` bit for bit
        only in the installed hipBLASLt's order of the sum (``stages/router.py``), so
        the build holds a step's to SGLang's own of the launch's normed rows
        (``region(s, "xn")``) before the launch serves."""
        raw = self.region(s, "logits")
        return raw.view(torch.float32).view(s, EXPERTS).clone()

    def close(self) -> None:
        for buf in self._scratch.values():
            buf.close()
        self.scratch = {}
