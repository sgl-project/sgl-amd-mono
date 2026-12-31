# SPDX-License-Identifier: Apache-2.0
"""What GLM-5.4 adds to a step's tables (``glm53/tables.py``), in one Triton launch: each
row's own rotary factors from its three-axis position and, for the second pass, its window
of its own bank.

Row s of the factors: pair i's angle is that of position ``mrope[axis_map[i], s]``, whose
cos and sin the bf16 copy of the rotary's table holds at [position, i] and
[position, 32 + i].

Row s of the window: the slots of its newest 128 tokens in the bank's pool, newest first
and -1 before the sequence's start, then their count, 0 for a pad row; the row's own slot
is the first, -1 for a pad row. They have the values of SGLang's ``_current_bank_window``,
some 25 small launches there: the request's token slots, each through the window pool's
map."""

from __future__ import annotations

import functools
from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

PAIRS = 32
WINDOW = 128


class WindowLookup(msgspec.Struct, frozen=True):
    """Where a step's windows are looked up: SGLang's request table [requests, tokens] of
    token slots, the batch's request rows, tokens a request, each row's write slot (0: a
    pad row) and position, and the window pool's slot of each of those slots, with -1
    last (None: the table's slots are the bank's own)."""

    req_to_token: torch.Tensor
    req_rows: torch.Tensor
    tokens_per_req: int
    out_cache_loc: torch.Tensor
    positions: torch.Tensor
    to_window: Optional[torch.Tensor] = None

    def readable(self) -> bool:
        """Whether the launch can read these tensors as they lie."""
        flat = [self.req_rows, self.out_cache_loc, self.positions]
        flat += [] if self.to_window is None else [self.to_window]
        return (
            self.req_to_token.dim() == 2
            and self.req_to_token.stride(1) == 1
            and all(t.dim() == 1 and t.stride(0) == 1 for t in flat)
            and self.out_cache_loc.numel() == self.positions.numel()
            and self.positions.numel() == self.req_rows.numel() * self.tokens_per_req
        )


# a step's sizes are not part of what is compiled: ``prewarm``'s compile is every step's
@triton.jit(
    do_not_specialize=(
        "mrope_stride",
        "max_position",
        "slots_stride",
        "tokens_per_req",
        "last_token",
        "S",
    )
)
def _loop_rows(
    mrope,
    mrope_stride,
    axis_map,
    cos_sin,
    max_position,
    cos,
    sin,
    slots,
    slots_stride,
    window,
    own_slots,
    req_rows,
    tokens_per_req,
    last_token,
    loc,
    positions,
    to_window,
    S,
    WINDOWS: tl.constexpr,
    MAPPED: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
):
    s = tl.program_id(0)
    i = tl.arange(0, P)
    in_step = i < (s < S).to(tl.int32) * P  # a [P] mask: all of the row or none
    axis = tl.load(axis_map + i)
    at = tl.load(mrope + axis * mrope_stride + s, mask=in_step, other=0).to(tl.int64)
    at = tl.minimum(at, max_position)
    c = tl.load(cos_sin + at * (2 * P) + i, mask=in_step, other=0.0)
    d = tl.load(cos_sin + at * (2 * P) + P + i, mask=in_step, other=0.0)
    tl.store(cos + s * P + i, c)
    tl.store(sin + s * P + i, d)
    if WINDOWS:
        j = tl.arange(0, N)
        one = tl.arange(0, 1)
        here = one + s < S
        live = tl.load(loc + s + one, mask=here, other=0) != 0
        pos = tl.load(positions + s + one, mask=here, other=0).to(tl.int64)
        # a padding row reads request row 0, as SGLang's does
        req = tl.load(req_rows + s // tokens_per_req + one, mask=here, other=0)
        req = tl.where(live, req, 0).to(tl.int64)
        token = pos - j
        known = (token >= 0) & (token <= last_token)
        slot = tl.load(
            slots + req * slots_stride + tl.minimum(tl.maximum(token, 0), last_token)
        ).to(tl.int64)
        if MAPPED:
            slot = tl.load(to_window + slot).to(tl.int64)
        slot = tl.where(known, slot, -1)
        tl.store(window + s * (N + 1) + j, tl.where(live, slot, 0).to(tl.int32))
        n = tl.minimum(pos + 1, N).to(tl.int32)
        tl.store(window + s * (N + 1) + N + one, tl.where(live, n, 0))
        own = tl.sum(tl.where(j == 0, slot, 0), axis=0)
        tl.store(own_slots + s + one, tl.where(live, own, -1))


def loop_rows(
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_sin: torch.Tensor,
    axis_map: torch.Tensor,
    mrope: torch.Tensor,
    S: int,
    bank: Optional[WindowLookup] = None,
    window: Optional[torch.Tensor] = None,
    own_slots: Optional[torch.Tensor] = None,
) -> None:
    """Fill the rows' factors ``cos`` and ``sin`` [W, 32] from positions ``mrope`` [3, >= S]
    and, with ``bank``, ``window`` [W, 129] and ``own_slots`` [W]."""
    W, windows = cos.shape[0], bank is not None
    if (
        cos_sin.dtype != torch.bfloat16
        or cos_sin.shape[1] != 2 * PAIRS
        or not cos_sin.is_contiguous()
        or axis_map.numel() != PAIRS
        or mrope.stride(1) != 1
        or mrope.shape[1] < S
    ):
        raise ValueError(
            f"GLM-5.4 step tables: rotary table {cos_sin.dtype} {tuple(cos_sin.shape)}, "
            f"axis map of {axis_map.numel()}, positions {tuple(mrope.shape)}"
        )
    if windows and (not bank.readable() or bank.positions.numel() < S):
        raise ValueError("GLM-5.4 step tables: a request table that is not packed")
    mapped = windows and bank.to_window is not None
    z = mrope  # the arguments a launch without windows does not read
    _loop_rows[(W,)](
        mrope,
        mrope.stride(0),
        axis_map,
        cos_sin,
        cos_sin.shape[0] - 1,
        cos,
        sin,
        bank.req_to_token if windows else z,
        bank.req_to_token.stride(0) if windows else 0,
        window if windows else z,
        own_slots if windows else z,
        bank.req_rows if windows else z,
        bank.tokens_per_req if windows else 1,
        bank.req_to_token.shape[1] - 1 if windows else 0,
        bank.out_cache_loc if windows else z,
        bank.positions if windows else z,
        bank.to_window if mapped else z,
        S,
        WINDOWS=windows,
        MAPPED=mapped,
        P=PAIRS,
        N=WINDOW,
        num_warps=1,
    )


def prewarm(cos_sin: torch.Tensor, axis_map: torch.Tensor) -> None:
    """Compile the launch's three forms at load, on two pad rows: a decode or verify
    step's with a window pool's map and without one, and a draft step's (no window). No
    step or graph capture then compiles it."""
    z = functools.partial(torch.zeros, device=cos_sin.device)
    rows = z(2, dtype=torch.int64)
    cos, sin = (z(2, PAIRS, dtype=torch.bfloat16) for _ in range(2))
    mrope = z(3, 2, dtype=torch.int64)
    window = z(2, WINDOW + 1, dtype=torch.int32), z(2, dtype=torch.int64)
    for to_window in (rows, None):
        bank = WindowLookup(
            req_to_token=z(1, 2, dtype=torch.int32),
            req_rows=rows,
            tokens_per_req=1,
            out_cache_loc=rows,
            positions=rows,
            to_window=to_window,
        )
        loop_rows(cos, sin, cos_sin, axis_map, mrope, 2, bank, *window)
    loop_rows(cos, sin, cos_sin, axis_map, mrope, 2)
