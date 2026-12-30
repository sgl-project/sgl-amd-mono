# SPDX-License-Identifier: Apache-2.0
"""The step kernel's copies of the checkpoint's tensors, kept while SGLang loads them
(``MonoSpec.load_tensor``): this rank's shard of each, in the layout the kernel reads.

SGLang's own modules on gfx1250 may hold a weight in another layout (a preshuffled
GEMM operand, another MoE backend's expert layout), so the kernel does not read them in
place: every weight it reads is copied here once, by its checkpoint name, before
SGLang converts it. The Engram tables are the exception: they are read in place from
SGLang's modules (``tables``), as they are too large to copy.

Shards, as the kernel indexes them at TP ``tp``, rank ``rank``:

- attention ``wq_b``: heads ``64 / tp`` a rank (rows); ``wo_a``: groups ``8 / tp`` a
  rank (rows); ``wo_b``: those groups' input columns; ``attn_sink``: the rank's heads;
- routed experts: intermediate columns ``2304 / tp`` a rank, padded to ``dims.MOE_IPAD``,
  in AITER's gfx1250 FlyDSL MXFP4 layout (``routed_w13`` and the functions below);
- shared expert: the same intermediate columns, FP8 as the checkpoint stores them;
- LM head and the Markov head's ``head``: the rank's vocab rows;
- everything else whole.
"""

from __future__ import annotations

import re

import torch

from . import iod_place
from .kernels import dims as D
from .kernels import iod_layout as IOD

KIND = "checkpoint"  # the copies' kind in SGLang's startup log of the weight copies
EXPERTS_KIND = "routed experts"
SCALE_PAD = 127  # the E8M0 code of 1.0: the scale of a padded (zero) weight block

H, I, PAD = D.HID, D.MOE_I, D.MOE_IPAD
VR = D.VR

# tensors the kernel never reads: the vision tower, the image-token router bias,
# the confidence head, and the Engram tables (read in place from SGLang's modules)
_SKIP = re.compile(
    r"^(vision\.|aligner\.|image_)|\.bias_vl$|confidence_head\.|\.engram\.embed\."
)
_EXPERT = re.compile(
    r"^(?P<stack>layers|mtp)\.(?P<i>\d+)\.ffn\.experts\.(?P<e>\d+)\.(?P<w>w[123])\.(?P<kind>weight|scale)$"
)
_SHARED = re.compile(
    r"^(layers|mtp)\.\d+\.ffn\.shared_experts\.(?P<w>w[123])\.(?P<kind>weight|scale)$"
)


def _rows(t: torch.Tensor, rank: int, parts: int) -> torch.Tensor:
    n = t.shape[0] // parts
    return t[rank * n : (rank + 1) * n]


def _cols(t: torch.Tensor, rank: int, parts: int) -> torch.Tensor:
    n = t.shape[1] // parts
    return t[:, rank * n : (rank + 1) * n]


def shard(name: str, t: torch.Tensor, rank: int, tp: int) -> torch.Tensor | None:
    """This rank's part of checkpoint tensor ``name`` (a view), or None when the kernel
    does not read it. Routed experts go through ``ExpertStack`` instead."""
    if _SKIP.search(name) or not name.startswith(
        ("layers.", "mtp.", "embed.", "head.", "norm.")
    ):
        return None
    if re.search(r"\.attn\.(wq_b|wo_a)\.(weight|scale)$", name):
        return _rows(t, rank, tp)
    if re.search(r"\.attn\.wo_b\.(weight|scale)$", name):
        return _cols(t, rank, tp)
    if name.endswith(".attn.attn_sink"):
        return _rows(t, rank, tp)
    if name == "head.weight" or name.endswith(".markov_head.head.weight"):
        return _rows(t, rank, tp)
    m = _SHARED.match(name)
    if m:  # gate / up: the rank's intermediate rows; down: its intermediate columns
        return _cols(t, rank, tp) if m["w"] == "w2" else _rows(t, rank, tp)
    return t


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    """A 1-byte tensor (FP8, E8M0, packed E2M1) as uint8, sharing storage."""
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


# ---------------------------------------------------------------- routed experts
def interleave_gate_up(
    gate: torch.Tensor, up: torch.Tensor, pad_rows: int, fill: int
) -> torch.Tensor:
    """``[2 pad_rows, K]`` from gate and up ``[rows, K]``: each padded to ``pad_rows``
    with ``fill``, then gate row i at row 2 i and up row i at row 2 i + 1 (the UG work
    unit's lanes read a 16-row tile's gate rows at the even rows and its up rows at
    the odd rows: kernels/moe.py, ``lane_offs``)."""
    rows, k = gate.shape
    out = torch.full((pad_rows, 2, k), fill, dtype=gate.dtype, device=gate.device)
    out[:rows, 0] = gate
    out[:rows, 1] = up
    return out.reshape(2 * pad_rows, k)


def shuffle_16x16(w: torch.Tensor) -> torch.Tensor:
    """AITER's ``shuffle_weight(w, (16, 16))`` of packed bytes ``[N, Kb]``:
    ``[N / 16][Kb / 32][2][16 rows][16 B]`` (kernels/moe.py, routed expert weights)."""
    n, kb = w.shape
    return w.view(n // 16, 16, kb // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, kb)


def scales_n32k4(s: torch.Tensor) -> torch.Tensor:
    """E8M0 codes ``[N, K / 32]`` as ``[N / 32][K / 128][32 rows][4 codes]``, flat a
    32-row group: ``[N / 32, K / 32 * 32]``."""
    n, kc = s.shape
    return s.view(n // 32, 32, kc // 4, 4).permute(0, 2, 1, 3).reshape(n // 32, kc * 32)


def routed_w13(gate, up, gate_s, up_s) -> tuple[torch.Tensor, torch.Tensor]:
    """One expert's ``(w13 [2 PAD, H / 2], s13 [2 PAD / 32, H / 32 * 32])`` from the
    rank's gate and up rows (``[I, H / 2]`` packed E2M1, ``[I, H / 32]`` E8M0)."""
    w = interleave_gate_up(as_bytes(gate), as_bytes(up), PAD, 0)
    s = interleave_gate_up(as_bytes(gate_s), as_bytes(up_s), PAD, SCALE_PAD)
    return shuffle_16x16(w), scales_n32k4(s)


def routed_w2(down, down_s) -> tuple[torch.Tensor, torch.Tensor]:
    """One expert's ``(w2 [H, PAD / 2], s2 [H / 32, PAD / 32 * 32])`` from the rank's
    down columns (``[H, I / 2]`` packed E2M1, ``[H, I / 32]`` E8M0), K padded to PAD."""
    down, down_s = as_bytes(down), as_bytes(down_s)
    w = torch.zeros((H, PAD // 2), dtype=torch.uint8, device=down.device)
    w[:, : down.shape[1]] = down
    s = torch.full((H, PAD // 32), SCALE_PAD, dtype=torch.uint8, device=down.device)
    s[:, : down_s.shape[1]] = down_s
    return shuffle_16x16(w), scales_n32k4(s)


class ExpertStack:
    """One layer's routed experts in the kernel's layout, filled an expert at a time as
    the loader yields its pieces (an expert's w13 once both its gate and up arrived). With
    the width plan's ``iod`` on that is the die-local layout (``iod_place``)."""

    def __init__(self, experts: int, device) -> None:
        def buf(*shape):
            return torch.empty((experts, *shape), dtype=torch.uint8, device=device)

        if IOD.ON:
            self.tensors = iod_place.empty_stack(experts, device)
        else:
            self.tensors = {
                "mw13": buf(2 * PAD, H // 2),
                "ms13": buf(2 * PAD // 32, H // 32 * 32),
                "mw2": buf(H, PAD // 2),
                "ms2": buf(H // 32, PAD // 32 * 32),
            }
        self.pending: dict[int, dict[str, torch.Tensor]] = {}
        self.done13: set[int] = set()
        self.done2: set[int] = set()
        self.experts = experts

    def add(
        self, e: int, w: str, kind: str, t: torch.Tensor, rank: int, tp: int
    ) -> None:
        part = _cols(t, rank, tp) if w == "w2" else _rows(t, rank, tp)
        got = self.pending.setdefault(e, {})
        got[f"{w}.{kind}"] = part.to(self.tensors["mw13"].device)
        T = self.tensors
        if all(k in got for k in ("w1.weight", "w3.weight", "w1.scale", "w3.scale")):
            w, s = routed_w13(
                got.pop("w1.weight"),
                got.pop("w3.weight"),
                got.pop("w1.scale"),
                got.pop("w3.scale"),
            )
            if IOD.ON:
                iod_place.pack_w13(T["mw13"], e, w[None], s[None])
            else:
                T["mw13"][e], T["ms13"][e] = w, s
            self.done13.add(e)
        if all(k in got for k in ("w2.weight", "w2.scale")):
            w, s = routed_w2(got.pop("w2.weight"), got.pop("w2.scale"))
            if IOD.ON:
                iod_place.pack_w2(T["mw2"], e, w[None], s[None])
            else:
                T["mw2"][e], T["ms2"][e] = w, s
            self.done2.add(e)
        if not got:
            self.pending.pop(e)

    def complete(self) -> bool:
        return len(self.done13) == len(self.done2) == self.experts and not self.pending


def keep(
    copies: dict,
    name: str,
    tensor: torch.Tensor,
    rank: int,
    tp: int,
    device,
    experts: dict,
) -> None:
    """Keep this rank's copy of checkpoint tensor ``name`` in ``copies`` (key
    ``(KIND, name)``), or add it to its layer's ``ExpertStack`` (``experts``: the
    layer prefix ``layers.i`` / ``mtp.j`` -> the number of routed experts)."""
    m = _EXPERT.match(name)
    if m:
        prefix = f"{m['stack']}.{m['i']}"
        key = (EXPERTS_KIND, prefix)
        stack = copies.get(key)
        if stack is None:
            stack = copies[key] = ExpertStack(experts[prefix], device)
        stack.add(int(m["e"]), m["w"], m["kind"], tensor, rank, tp)
        return
    part = shard(name, tensor, rank, tp)
    if part is not None:
        copies[(KIND, name)] = part.to(device=device, copy=True).contiguous()
