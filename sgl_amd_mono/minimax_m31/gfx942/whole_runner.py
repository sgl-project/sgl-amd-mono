# SPDX-License-Identifier: Apache-2.0
"""Host side of the whole layer launch on gfx942 (``whole_layer``): one compiled
kernel and scratch region per row count of one TP rank, their shared epoch block,
the launches' tables, and the checks that every launch stays resident and inside
the buffers it is handed. ``WholeRunner`` is a layer's launches, ``EntryRunner``
the step's first."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.cache import ensure_writable_flydsl_cache
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only

from .layer import EPOCH_WORDS, assert_resident
from .layout import WIDTHS, peer_bytes
from .runner import DEFAULT_DEADLINE_S
from .stages.front import HEAD
from .whole_layer import (
    NUMBERS,
    EntryBuild,
    WholeBuild,
    build_launch,
    check_launch,
    kernel_args,
    kernel_name,
    launch_bytes,
    scratch_bytes,
    scratch_layout,
    step_args,
    table_names,
)

# The step tensors' element types: SGLang's int64 rows, its int32 slot table, the
# bf16 caches and rotary cache.
_INT64 = ("input_ids", "seq_lens", "req_pool_indices", "locs", "positions")
_POOLS = ("k_cache", "v_cache", "k_pool", "v_pool", "ik_pool")
# The routed experts as SGLang's W4A16 path holds them: [experts, K, N] views of the
# row-major [experts, N, K] bytes the launch reads (``layer.WEIGHTS``).
_VIEWS = ("w13", "s13", "w2", "s2")


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def in_memory_order(name: str, t: torch.Tensor) -> bool:
    """Whether a launch that reads ``t`` at its address reads the tensor's own bytes,
    all of them: a contiguous tensor, or one of the routed experts' as a transposed
    view of contiguous rows."""
    if t.is_contiguous():
        return True
    return name in _VIEWS and t.dim() == 3 and t.transpose(1, 2).is_contiguous()


def cross_card_waits(key) -> tuple[int, ...]:
    """The launch's waits for the other ranks' pairs (``seam.sum_ranks``), as the guard
    numbers a launch's waits in the order it meets them (the sites of
    ``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after``): a layer's launch has two, the sum
    of the attention's parts and the sum after the MLP, and the entry launch one, the
    embeddings' sum. A rank that stalls at a launch's last one has pushed its own pairs
    by then: the other ranks finish that launch and stop at their next. One that stalls
    at a layer's first never pushes its pair of the sum after the MLP, where the others
    then stop in the same launch. The numbers count the waits of the stages before
    them, the MLP's among them, so they are not derived here: the unit test reads them
    off the traced kernels."""
    if isinstance(key, EntryBuild):
        return (1,)
    return (3, 7) if key.dense else (3, 14)


def step_numbers(key, device: torch.device, step: dict) -> tuple[int, int, int, int]:
    """The host's check of a step's tensors (``whole_layer.step_args`` of ``key``, by
    name) before a launch reads them at their addresses, and the sizes the launch
    takes of them (``whole_layer.NUMBERS``): the slot table's rows and columns, the
    caches' slots, the rotary cache's rows. Each tensor has SGLang's element type, is
    contiguous and is on ``device``, the launch's: the address of a tensor left on
    the CPU or on another card is not one of this card's. Raises ``ValueError``."""
    name = kernel_name(key)
    if set(step) != set(step_args(key)):
        raise ValueError(f"{name} takes {step_args(key)}, not {sorted(step)}")
    for arg, t in step.items():
        want = torch.int64 if arg in _INT64 else torch.bfloat16
        if arg == "r2t":
            want = torch.int32
        if t.dtype != want or not t.is_contiguous() or t.device != device:
            raise ValueError(
                f"{name}: {arg} is {t.dtype} on {t.device}"
                f"{'' if t.is_contiguous() else ', not contiguous'}, not {want} on "
                f"{device}"
            )
    r2t, rope = step["r2t"], step.get("rope")
    slots = next(step[arg] for arg in _POOLS if arg in step).shape[0]
    for arg in _POOLS:
        if arg in step and tuple(step[arg].shape) != (slots, 1, HEAD):
            raise ValueError(
                f"{name}: {arg} is {tuple(step[arg].shape)}, the caches bf16 "
                f"[{slots}, 1, {HEAD}]"
            )
    if r2t.dim() != 2 or (rope is not None and rope.dim() != 2):
        raise ValueError(f"{name}: r2t and rope are [rows, columns] tensors")
    return r2t.shape[0], r2t.shape[1], slots, 0 if rope is None else rope.shape[0]


class WholeTable(NamedTuple):
    """A launch's table (``whole_layer.table_names``): its int64 addresses on the
    device, the tensors behind them (kept alive here) and the bytes each holds."""

    addresses: torch.Tensor
    tensors: dict
    nbytes: dict


class WholeRunner:
    """``sym``: this rank's peer buffer; ``peers``: every rank's, int64 on the
    device; ``sym_bytes``: the bytes of each. The kernels move the epoch on
    themselves, so every rank that runs the same launches agrees on it. Runners on
    one peer buffer must share ``epoch``: a tag repeated over the buffer's lifetime
    could match a stale pair. ``build``: ``WholeBuild``'s fields but the width and
    the TP size."""

    KEY = WholeBuild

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
        ensure_writable_flydsl_cache()
        device = torch.device(device)
        self.tp, self.rank, self.sym, self.peers = tp, rank, sym, peers
        self.sym_bytes = peer_bytes(tp) if sym_bytes is None else sym_bytes
        self.widths, self.device = widths, device
        fault = guard.fault_injection(rank)
        if fault is not None:
            build = {"fault_site": fault[0], "fault_after": fault[1], **build}
        self.keys = {s: self.KEY(rows=s, tp=tp, **build) for s in widths}
        if epoch is None:
            epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=device)
        assert epoch.numel() >= EPOCH_WORDS, "the epoch block holds a mark a CTA"
        # every launch reads these two at their addresses, as it does a step's tensors
        for arg, t, want in (
            ("peers", peers, torch.int64),
            ("epoch", epoch, torch.int32),
        ):
            if t.dtype != want or not t.is_contiguous() or t.device != device:
                raise ValueError(
                    f"{type(self).__name__}: {arg} is {t.dtype} on {t.device}"
                    f"{'' if t.is_contiguous() else ', not contiguous'}, not {want} on "
                    f"{device}"
                )
        self.epoch = epoch
        self.set_deadline(DEFAULT_DEADLINE_S)
        # the hand-off regions, uncached as the peer buffer is: every CTA reads a
        # line at its home memory, whichever compute unit's cache holds an older one
        self._scratch = {
            s: PeerBuffer(scratch_bytes(key), None, rank, 1, device)
            for s, key in self.keys.items()
        }
        self.scratch = {s: buf.bytes for s, buf in self._scratch.items()}
        self._launch = {s: build_launch(key) for s, key in self.keys.items()}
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

    def table(self, s: int, named) -> WholeTable:
        """The table of a width's launches of one layer. ``named``: the tensors of
        ``whole_layer.TABLE`` by name (a mapping, or an object with them as
        attributes): the layer's weights, the next layer's, and the six buffers of
        this width a launch hands the next (after the last layer: the model's norm
        weight as ``norm2_w``, and ``hidden``; the entry launch: ``whole_layer.
        ENTRY_TABLE``). Each must hold the bytes the launch reads or writes of it
        (``launch_bytes``): a launch addresses them by its key's shapes, so a
        smaller tensor would be read or written past its end. The launch reads a
        tensor at its address (``in_memory_order``). What the launch does not read
        may be left out."""
        by_key = hasattr(named, "__getitem__")
        need = launch_bytes(self.keys[s], 1, 8, 1, 1)
        names = table_names(self.keys[s])
        tensors = {}
        for name in names:
            if by_key:
                t = named[name] if name in named else None
            else:
                t = getattr(named, name, None)
            if t is not None:
                tensors[name] = t
            elif name in need:
                raise ValueError(f"{kernel_name(self.keys[s])}: no {name} in its table")
        nbytes = {}
        for name, t in tensors.items():
            if not in_memory_order(name, t) or t.device != self.device:
                raise ValueError(
                    f"{kernel_name(self.keys[s])}: {name} is not a contiguous tensor "
                    f"of {self.device} ({tuple(t.shape)}, strides "
                    f"{tuple(t.stride())}, {t.dtype}, {t.device})"
                )
            nbytes[name] = _nbytes(t)
            # (a weight the layer's launch does not read has no entry in ``need``)
            if nbytes[name] < need.get(name, 0):
                raise ValueError(
                    f"{kernel_name(self.keys[s])} reads {need[name]} bytes of {name}, "
                    f"which holds {nbytes[name]} ({tuple(t.shape)}, {t.dtype})"
                )
        addresses = torch.tensor(
            [tensors[name].data_ptr() if name in tensors else 0 for name in names],
            dtype=torch.int64,
            device=self.device,
        )
        return WholeTable(addresses, tensors, nbytes)

    def _args(self, s: int, step: dict, numbers: tuple, table: torch.Tensor, mode):
        tensors = [name for name, _ in kernel_args(self.keys[s])][: -len(NUMBERS) - 7]
        return (
            # (a tensor the launch does not read: no address)
            *(step[name].data_ptr() if name in step else 0 for name in tensors),
            *numbers,
            table.data_ptr(),
            self.scratch[s].data_ptr(),
            self.sym,
            self.peers.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            mode,
            torch.cuda.current_stream(),
        )

    def warm(self, compute_units: int | None = None) -> None:
        """Compile every width and refuse one that would not stay resident (its
        registers and stack are known only once it is compiled); then load it (a
        launch that returns at once). With ``compute_units``, also refuse a width
        whose grid the driver would not keep resident."""
        import flydsl.compiler as flyc

        for s in self.widths:
            words = len(table_names(self.keys[s]))
            dummy = torch.zeros(words, dtype=torch.int64, device=self.device)
            step = dict.fromkeys(step_args(self.keys[s]), dummy)
            name = kernel_name(self.keys[s])
            if s not in self._compiled:
                compile_only(self._launch[s])
                self.budget[s] = assert_resident(self._launch[s], name)
                args = self._args(s, step, (0,) * len(NUMBERS), dummy, 0)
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

    def __call__(self, s: int, table: WholeTable, **step) -> None:
        """One launch of width ``s`` with a layer's ``table`` on a step's tensors
        (``whole_layer.step_args`` of the width's key, by name): SGLang's
        ``seq_lens`` and ``req_pool_indices`` (int64 a request), ``locs`` and
        ``positions`` (int64 a row), its slot table ``r2t`` (int32 ``[rows,
        positions]``), this layer's K / V caches and the next layer's K / V / index
        K (bf16 ``[slots, 1, 128]``) and the rotary cache ``rope`` (bf16
        ``[positions, 64]``). Every buffer is held to this runner's device and to
        the bytes the launch reads or writes of it first. The launch reads the
        table's ``q``, ``topk`` and ``res_in`` and writes its ``res_new``, ``q_out``
        and ``topk_out``, and the rows of the next layer's caches at ``locs``; a
        "final" launch takes no ``positions``, next layer's caches or ``rope`` and
        writes ``res_new`` and ``hidden``. The entry launch takes the step's tokens
        ``input_ids`` (int64 a row) and layer 0's caches as the next layer's, no
        ``k_cache`` or ``v_cache``, and writes ``res_new``, ``q_out`` and
        ``topk_out``."""
        key = self.keys[s]
        name = kernel_name(key)
        numbers = step_numbers(key, self.device, step)
        have = {arg: _nbytes(t) for arg, t in step.items()}
        have.update(table.nbytes)
        have.update(
            wtab=_nbytes(table.addresses),
            scratch=_nbytes(self.scratch[s]),
            sym=self.sym_bytes,
            peers=_nbytes(self.peers),
            epoch=_nbytes(self.epoch),
        )
        check_launch(key, have, *numbers)
        if s not in self._compiled:
            raise RuntimeError(f"{name}: warm() builds a launch before its first call")
        self._compiled[s](*self._args(s, step, numbers, table.addresses, 1))

    def region(self, s: int, name: str) -> torch.Tensor:
        """A view of a scratch region of the width's last launch (the tests and the
        check mode): ``core`` is the attention output, ``resm`` the residual after
        attention, ``fo`` the reduced MLP output, ``iqn`` / ``ikn`` the next
        layer's index Q and index K of the step's rows (not of a "final" launch);
        ``layer``'s regions by their names (``xn``, ``logits``, ...)."""
        off, nbytes = scratch_layout(self.keys[s])[name]
        return self.scratch[s][off : off + nbytes]

    def close(self) -> None:
        for buf in self._scratch.values():
            buf.close()
        self.scratch = {}


class EntryRunner(WholeRunner):
    """The step's first launch (``whole_layer.build_whole_entry``) of one TP rank:
    ``WholeRunner`` on ``whole_layer.EntryBuild``, whose ``build`` names the rank's
    shard of the vocabulary (``vocab``, ``org_start``, ``org_end``, ...). It may
    have a peer buffer and an ``epoch`` of its own or share the layers' runner's (a
    launch waits for the pairs of its own tag alone): where it shares them it is
    the step's first launch on them."""

    KEY = EntryBuild
