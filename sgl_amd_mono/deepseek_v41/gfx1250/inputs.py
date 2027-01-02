# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from karverma-amd/vllm's port (vllm/models/deepseek_v41/amd/mono/gfx1250/
# inputs.py), itself from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/{inputs,step_plans,step_prep}.py
"""A step's inputs, in the step buffers of `tables.StepTables`.

The step's preparation launch (`kernels/prep.py`) writes them on the device.
`fill_step` defines them: the same values as tensor operations, the reference
check mode and the tests hold that launch against. `SamplingRows` is the host
side: each row's sampling words from its request's parameters, staged in
page-locked memory the launch reads. `StepPages` makes a request's page tables
from SGLang's `req_to_token` row and SWA mapping, and `engram_lookback` its
lookback window from SGLang's Engram history.

A request has `ROWS` rows at consecutive positions: its last sampled token,
then its `ROWS - 1` drafts. Row j's logits verify draft j + 1; the last row
samples the bonus token.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from . import buffers
from .config import ROWS_PER_REQ as ROWS
from .kernels import dims as D
from .weights import MonoUnsupported

T = buffers.T_MAX
ILW = buffers.ILW
RATIOS = (1, 2)
# forced acceptance's marker in a request's bonus row (`kernels.sample`): that
# row verifies no draft, so its words 5..7 are free
SIM_MAGIC = 0x53494D41
# the sampling row whose word 7 is the step's output slot, past every served row (`kernels.sample.OUT_SLOT_ROW`), and
# the rows of the sampling words (`kernels.sample.SP_ROWS`): the runner checks both against the kernel's
OUT_SLOT_ROW = 47 if D.SERVE_MAX_ROWS < 48 else D.SERVE_MAX_ROWS
SP_ROWS = max(T, OUT_SLOT_ROW + 1)
INT64_MIN = -(1 << 63)
NGRAM = 4  # Engram's n-gram: a row's token and the 3 before it (`kernels.engram.NGR`)
SNAP_BLOCKED, SNAP_NO_LOOKUP = (
    -1,
    -2,
)  # a snapshot word that blocks the n-gram; a row that looks nothing up


def step_refusal(rows: int, end: int, table_words: int) -> str | None:
    """Why the kernel does not take a step of `rows` rows whose furthest
    position is `end - 1`, with block tables of `table_words` blocks a
    request; None when it does. Identical on every rank."""
    if rows <= 0 or rows % ROWS or rows > T:
        return f"{rows} rows (whole requests of {ROWS}, at most {T})"
    if end > ILW:
        return f"context of {end} tokens (the index scorer holds {ILW})"
    if -(-end // (1 << D.WBLK_SH)) > table_words:
        return (
            f"position {end - 1} is past the window block table ({table_words} blocks)"
        )
    return None


def _plan(plan: torch.Tensor, keep: torch.Tensor, rows4: torch.Tensor) -> None:
    """The kept rows of `rows4` [n][4], in order, at the head of `plan`
    ([T x 4] flat); every other row -1 (the kernel skips a negative position).
    Fixed shapes: a stable sort moves the kept rows first."""
    n = rows4.shape[0]
    order = torch.sort((~keep).to(torch.int8), stable=True).indices
    out = torch.where(keep[order][:, None], rows4[order], rows4.new_full((), -1))
    plan.view(T, 4)[:n].copy_(out)
    plan.view(T, 4)[n:].fill_(-1)


def engram_snapshot(
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    table_rows: torch.Tensor,
    lookback: torch.Tensor,
    token_map: torch.Tensor,
    pad_id: int,
    dead_token: int,
) -> torch.Tensor:
    """Engram's lookback snapshot `[rows, NGRAM]` int64: column k is the
    compressed id of the token k before the row's own (vLLM's
    `NgramHashState.forward`, before its hashing; the target entry hashes the
    snapshot and looks the rows up).

    A request's rows are consecutive positions, so the token k back is the
    step's own for k up to the row's place in its request, then column
    k - place - 1 of the request's `lookback` row (`[requests, depth]`, -1: not
    held). `SNAP_BLOCKED` where the position is before the request's first or
    the token is the image token `dead_token` (the n-gram is blocked from
    there on); `pad_id` where the window does not hold the token. A row whose
    own token is the image token is `SNAP_NO_LOOKUP`: its Engram output is
    zero, as its masked gate's.
    """
    rows = positions.numel()
    pos = positions.to(torch.int64)
    ids = input_ids.reshape(-1).to(torch.int64)
    req = table_rows.to(torch.int64)
    row = torch.arange(rows, device=pos.device)
    local = row % ROWS
    depth = lookback.shape[1]
    out = torch.empty(rows, NGRAM, dtype=torch.int64, device=pos.device)
    for k in range(NGRAM):
        own = local >= k
        col = k - 1 - local
        held = lookback[req, col.clamp(0, depth - 1)].to(torch.int64)
        known = ~own & (col < depth) & (held >= 0)
        token = torch.where(own, ids[(row - k).clamp_min(0)], held.clamp_min(0))
        value = token_map[token].to(torch.int64)
        value = torch.where(token == dead_token, SNAP_BLOCKED, value)
        value = torch.where(own | known, value, pad_id)
        out[:, k] = torch.where(pos < k, SNAP_BLOCKED, value)
    out[:, 0] = torch.where(ids == dead_token, SNAP_NO_LOOKUP, out[:, 0])
    return out


def fill_step(
    S: dict,
    scratch: dict,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    table_rows: torch.Tensor,
    state_tables: dict,
    draft_rope: torch.Tensor,
    lookback: torch.Tensor,
    token_map: torch.Tensor,
    pad_id: int,
    dead_token: int,
    extra_write: int = ROWS - 1,
) -> None:
    """One step's device inputs, but for its sampling words (`SamplingRows`).

    Args:
        S: `StepTables.step`.
        scratch: the runner's scratch (`cnt`, `ss`, `mbest` restart a step).
        positions: `[rows]` each row's position.
        input_ids: `[rows]` each row's token.
        table_rows: `[rows]` each row's request: its row of the block tables
            (one request a step: row 0).
        state_tables: ratio-2 kv source layer -> `[requests, 1]` int32, each
            request's ring (its `req_pool_idx`: SGLang's pair state rows
            `req_pool_idx * RING ..`).
        draft_rope: the draft layers' RoPE table (fp32 `[positions][dims.RCS]`).
        lookback, token_map, pad_id, dead_token: as `engram_snapshot`.
        extra_write: positions past a compression group a step may rewrite
            (the speculative tokens).
    """
    rows = positions.numel()
    req = rows // ROWS
    pos = positions.to(torch.int64)
    pos32 = pos.to(torch.int32)
    ids = input_ids.reshape(-1).to(torch.int32)
    breq = table_rows.to(torch.int32)
    S["rpos"][:rows].copy_(pos)
    S["tids"][:rows].copy_(ids)
    S["dids"][: req * (ROWS - 1)].copy_(ids.view(req, ROWS)[:, 1:].reshape(-1))
    # a row's window: positions max(p - WINDOW + 1, 0) .. p, through its request's block-table row
    first = (pos32 - (D.WINDOW - 1)).clamp_min(0)
    meta = S["kmeta"].view(T, 4)
    meta[:rows].copy_(
        torch.stack([first, pos32 - first + 1, breq, torch.zeros_like(breq)], 1)
    )
    meta[rows:].zero_()  # pad rows: no window
    S["ibat"][:rows].copy_(breq)
    S["ibat"][rows:].fill_(-1)
    # the draft context's RoPE rows: the table's row at each position
    cs = draft_rope.index_select(0, pos)
    half = D.RCS // 2
    S["ctx_rcos"].view(T, half)[:rows].copy_(cs[:, :half])
    S["ctx_rsin"].view(T, half)[:rows].copy_(cs[:, half:])
    # the visible compressed rows and the compress / write plans of each ratio: [row, request, position, window_len]
    j = torch.arange(rows, device=pos.device, dtype=torch.int32) % ROWS
    end = pos32 - j + ROWS  # the request's end: its rows are consecutive positions
    row = torch.arange(rows, device=pos.device, dtype=torch.int32)
    for r in RATIOS:
        S[f"ibound{r}"][:rows].copy_((pos32 + 1) // r)
        rows4 = torch.stack([row, breq, pos32, (r - 1 - j).clamp_min(0)], 1)
        _plan(S[f"cplan{r}"], (pos32 + 1) % r == 0, rows4)
        _plan(S[f"wplan{r}"], pos32 + r + extra_write >= end, rows4)
    for layer, table in state_tables.items():
        S[f"slots{layer}"][:req].copy_(table[:req, 0].to(torch.int32))
    S["snap"].view(T, NGRAM)[:rows].copy_(
        engram_snapshot(
            positions, input_ids, table_rows, lookback, token_map, pad_id, dead_token
        )
    )
    # the launch counts / maxes into these: they restart a step
    scratch["cnt"].zero_()
    scratch["ss"].zero_()
    scratch["mbest"].view(torch.int64).fill_(INT64_MIN)


class SamplingRows:
    """The step's sampling words `[SP_ROWS][8]` (`kernels.sample.SPW`): invT f32,
    top_p f32, seed i32, greedy i32 | draft invT f32, hasq i32, qsrc i32,
    seed_acc i32, staged in a pinned buffer for a non-blocking copy.

    A request's rows share its sampling. Temperature 0 is the argmax and the
    argmax match; else the drafts are sampled from q (logits / temperature)
    and verified against p (the top-p set) by the probability ratio. q is the
    kernel's own of the last launch when that launch drew the request's
    drafts (`hasq`, its row there `qsrc`), else the one-hot rule.
    """

    def __init__(self, forced: tuple[int, float] | None = None) -> None:
        self.forced = forced
        self.step_no = 0
        self.drafted: dict[str, int] = {}  # request id -> its row of the last launch
        self.seeded: dict[
            str, int
        ] = {}  # request id -> its steps so far (this step's requests only)
        self.pinned = torch.empty(
            SP_ROWS, 8, dtype=torch.float32, pin_memory=torch.cuda.is_available()
        )
        self.pinned_np = self.pinned.numpy()

    def fill(self, *args, **kwargs) -> None:
        """Stages the words of this step's requests (``words``, then ``stage``)."""
        self.stage(self.words(*args, **kwargs))

    def stage(self, words: np.ndarray) -> None:
        """Writes ``words`` to the pinned rows: only once the last preparation launch,
        which read them, is done."""
        self.pinned_np[:] = words

    def words(
        self,
        req_ids,
        temperatures,
        top_ps,
        seeds=None,
        out_slot: int = 0,
        draft_temperatures=None,
    ) -> np.ndarray:
        """The words of this step's requests (in batch order), not staged yet.
        `seeds[i]`: the request's own seed, None for the step counter's.
        `draft_temperatures`: the temperature each request's drafts are
        sampled at (None: its own). The verify weighs a draft by the q it was drawn from, so any
        value keeps the output distribution."""
        req = len(req_ids)
        n = req * ROWS
        if n > T:
            raise MonoUnsupported(f"{req} requests")
        temps = np.asarray(temperatures, dtype=np.float32)[:req]
        greedy = temps == 0
        inv_t = np.where(greedy, 1.0, 1.0 / np.maximum(temps, 1e-6)).astype(np.float32)
        drafts = (
            temps
            if draft_temperatures is None
            else np.asarray(draft_temperatures, dtype=np.float32)[:req]
        )
        if ((drafts == 0) != greedy).any():
            raise MonoUnsupported("greedy drafts for a sampled request")
        inv_td = np.where(greedy, 1.0, 1.0 / np.maximum(drafts, 1e-6)).astype(
            np.float32
        )
        sp = np.zeros((SP_ROWS, 8), dtype=np.float32)
        ints = sp.view(np.int32)
        sp[:, 0], sp[:, 1], sp[:, 4] = 1.0, 1.0, 1.0
        ints[:, 3] = 1  # rows past the batch: greedy
        sp[:n, 0] = np.repeat(inv_t, ROWS)
        sp[:n, 4] = np.repeat(inv_td, ROWS)
        sp[:n, 1] = np.repeat(
            np.where(greedy, 1.0, np.asarray(top_ps, dtype=np.float32)[:req]), ROWS
        )
        ints[:n, 3] = np.repeat(greedy.astype(np.int32), ROWS)
        ints[:n, 5] = np.repeat([int(r in self.drafted) for r in req_ids], ROWS)
        ints[:n, 6] = np.repeat([self.drafted.get(r, 0) for r in req_ids], ROWS)
        self.step_no += 1
        # a seeded request draws the same noise on every run: its seed and its own step count replace the launch count
        self.seeded = {r: self.seeded.get(r, 0) + 1 for r in req_ids}
        base = np.array(
            [
                self.step_no
                if seeds is None or seeds[i] is None
                else (int(seeds[i]) * 0x1000193 + self.seeded[r]) & 0x7FFFFFFF
                for i, r in enumerate(req_ids)
            ],
            dtype=np.int64,
        )
        rr = np.repeat(np.arange(req, dtype=np.int64), ROWS)
        b = np.repeat(base, ROWS)
        ints[:n, 2] = ((b * 0x9E3779B1 + rr * 0x85EBCA77) & 0x7FFFFFFF).astype(np.int32)
        ints[:n, 7] = (
            (b * 0xC2B2AE35 + rr * 0x27D4EB2F + 0x165667B1) & 0x7FFFFFFF
        ).astype(np.int32)
        ints[OUT_SLOT_ROW, 7] = out_slot
        if self.forced is not None:
            bonus = slice(ROWS - 1, n, ROWS)
            ints[bonus, 5] = SIM_MAGIC
            ints[bonus, 6] = self.forced[0]
            sp[bonus, 7] = np.float32(self.forced[1])
        self._next = {r: i for i, r in enumerate(req_ids)}
        return sp

    def launched(self) -> None:
        """The launch drew these requests' next drafts and kept their q."""
        self.drafted = self._next

    def forget(self, req_ids=None) -> None:
        """Another path drew these requests' (None: every request's) next
        drafts: their verification has no kernel q."""
        if req_ids is None:
            self.drafted = {}
        for r in req_ids or ():
            self.drafted.pop(r, None)


class StepPages:
    """The requests' page tables, int32 `[requests, pages]` at fixed addresses (a step graph
    replays them), a row a request in batch order; `fill` and `fill_window` write row 0: the full pool's (`full`: page of position p is entry p >> log2 P,
    the compressed and index caches' too), the SWA pool's (`window`) and, when serving,
    the DSpark draft's SWA pool's (`draft`), from SGLang's `req_to_token` row and each
    pool's full -> SWA location mapping (`P`: SGLang's page size).

    SGLang's paged allocators keep position p at offset p % P of its page, in the full
    and the SWA pools alike, so a page's first location names it. The step's own rows
    are taken from their locations (`out_cache_loc`), which `req_to_token` may not hold
    yet. Pages past the request's end keep stale entries; the kernel reads none."""

    def __init__(self, pages: int, page_size: int, device, requests: int = 1) -> None:
        self.page = page_size
        self.full = torch.zeros(requests, pages, dtype=torch.int32, device=device)
        self.window = torch.zeros(requests, pages, dtype=torch.int32, device=device)
        self.draft = torch.zeros(requests, pages, dtype=torch.int32, device=device)

    def fill(
        self,
        req_to_token_row: torch.Tensor,
        prefix: int,
        positions: torch.Tensor,
        locs: torch.Tensor,
        swa_mapping: torch.Tensor,
        draft_mapping: torch.Tensor | None = None,
    ) -> None:
        """`prefix`: the request's tokens before the step, or a host bound above it
        (pages past the true prefix take stale entries the step rows then replace);
        `positions` and `locs`: the step's rows' positions and full-pool locations.
        Reads nothing back to the host."""
        P = self.page
        n = -(-prefix // P)
        if n + 1 >= self.full.shape[1]:
            raise MonoUnsupported(f"a request of {prefix} tokens past the page tables")
        if self.full.is_cuda:
            # one launch instead of about 20 small ones (a serving round's host time)
            last = (prefix + ROWS - 1) // P + 1  # pages the step's rows can reach
            draft = self.draft if draft_mapping is not None else self.window
            _fill_pages[(triton.cdiv(last, FILL_BLOCK),)](
                req_to_token_row,
                positions,
                locs,
                swa_mapping,
                swa_mapping if draft_mapping is None else draft_mapping,
                self.full,
                self.window,
                draft,
                n,
                last,
                positions,
                P=P,
                ROWS=positions.numel(),
                HAS_DRAFT=draft_mapping is not None,
                BLOCK=FILL_BLOCK,
                WINDOW=False,
            )
            return
        maps = [(self.window, swa_mapping)]
        if draft_mapping is not None:
            maps.append((self.draft, draft_mapping))
        if n:
            first = req_to_token_row[: n * P : P].to(torch.int64)
            n = first.numel()
            self.full[0, :n] = (first // P).to(torch.int32)
            for table, mapping in maps:
                table[0, :n] = (mapping[first] // P).to(torch.int32)
        loc = locs.to(torch.int64)
        page = positions.to(torch.int64) // P
        self.full[0].index_put_((page,), (loc // P).to(torch.int32))
        for table, mapping in maps:
            table[0].index_put_((page,), (mapping[loc] // P).to(torch.int32))

    def fill_window(
        self,
        req_to_token_row: torch.Tensor,
        prefix: int,
        seq_lens: torch.Tensor,
        swa_mapping: torch.Tensor,
        draft_mapping: torch.Tensor,
        positions: torch.Tensor,
        locs: torch.Tensor,
    ) -> None:
        """`fill` for a step whose rows are the `ROWS` positions from `seq_lens[0]`
        (device), at the locations `req_to_token` holds for them (SGLang's allocator
        filled them): also writes the positions (int64) and the locations (int64) to
        `positions` and `locs`. One launch, no host read."""
        P = self.page
        n = -(-prefix // P)
        if n + 1 >= self.full.shape[1]:
            raise MonoUnsupported(f"a request of {prefix} tokens past the page tables")
        last = (prefix + ROWS - 1) // P + 1
        _fill_pages[(triton.cdiv(last, FILL_BLOCK),)](
            req_to_token_row,
            positions,
            locs,
            swa_mapping,
            draft_mapping,
            self.full,
            self.window,
            self.draft,
            n,
            last,
            seq_lens,
            P=P,
            ROWS=positions.numel(),
            HAS_DRAFT=True,
            BLOCK=FILL_BLOCK,
            WINDOW=True,
        )

    def fill_windows(
        self,
        req_to_token: torch.Tensor,
        slots: torch.Tensor,
        prefix: int,
        seq_lens: torch.Tensor,
        swa_mapping: torch.Tensor,
        draft_mapping: torch.Tensor,
        positions: torch.Tensor,
        locs: torch.Tensor,
    ) -> None:
        """`fill_window` for each request of a batch, in one launch: row q from
        `req_to_token[slots[q]]` at `seq_lens[q]`. `prefix`: a host bound on every
        length. `positions` and `locs`: `[requests * ROWS]`, request by request."""
        P = self.page
        requests = seq_lens.numel()
        if requests > self.full.shape[0]:
            raise MonoUnsupported(f"{requests} requests past the page tables")
        if -(-prefix // P) + 1 >= self.full.shape[1]:
            raise MonoUnsupported(f"a request of {prefix} tokens past the page tables")
        blocks = triton.cdiv((prefix + ROWS - 1) // P + 1, FILL_BLOCK)
        _fill_windows[(blocks * requests,)](
            req_to_token,
            slots,
            seq_lens,
            swa_mapping,
            draft_mapping,
            self.full,
            self.window,
            self.draft,
            positions,
            locs,
            blocks,
            req_to_token.stride(0),
            self.full.stride(0),
            P=P,
            ROWS=ROWS,
            BLOCK=FILL_BLOCK,
        )


FILL_BLOCK = 256


@triton.jit
def _page_of(x, P: tl.constexpr):
    # torch floor division of a location by the page size (-1 for unmapped ones)
    return tl.where(x < 0, -1, x // P).to(tl.int32)


@triton.jit
def _fill_pages(
    ROW,
    POS,
    LOC,
    SWA,
    DSWA,
    FULL,
    WIN,
    DRAFT,
    n,
    last,
    SEQ,
    P: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """`StepPages.fill` in one launch: page i < n from the first location of its
    page in the `req_to_token` row, unless a step row lies in page i (then from that
    row's location); pages past n only where a step row lies. `WINDOW`: the step's
    rows are positions SEQ[0] + r at their `req_to_token` locations, and program 0
    writes them to `POS` and `LOC` (`StepPages.fill_window`)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    known = i < n
    first = tl.load(ROW + i.to(tl.int64) * P, mask=known, other=0).to(tl.int64)
    f = _page_of(first, P)
    w = _page_of(tl.load(SWA + first, mask=known, other=0).to(tl.int64), P)
    if HAS_DRAFT:
        d = _page_of(tl.load(DSWA + first, mask=known, other=0).to(tl.int64), P)
    hit = i < 0
    if WINDOW:
        seq = tl.load(SEQ).to(tl.int64)
    for r in tl.static_range(ROWS):
        if WINDOW:
            pos = seq + r
            loc = tl.load(ROW + pos).to(tl.int64)
            if tl.program_id(0) == 0:
                tl.store(POS + r, pos)
                tl.store(LOC + r, loc)
        else:
            pos = tl.load(POS + r).to(tl.int64)
            loc = tl.load(LOC + r).to(tl.int64)
        on = i == pos // P
        hit = hit | on
        f = tl.where(on, _page_of(loc, P), f)
        w = tl.where(on, _page_of(tl.load(SWA + loc).to(tl.int64), P), w)
        if HAS_DRAFT:
            d = tl.where(on, _page_of(tl.load(DSWA + loc).to(tl.int64), P), d)
    keep = (known | hit) & (i < last)
    tl.store(FULL + i, f, mask=keep)
    tl.store(WIN + i, w, mask=keep)
    if HAS_DRAFT:
        tl.store(DRAFT + i, d, mask=keep)


@triton.jit
def _fill_windows(
    R2T,
    SLOTS,
    SEQ,
    SWA,
    DSWA,
    FULL,
    WIN,
    DRAFT,
    POS,
    LOC,
    blocks,
    rstride,
    pstride,
    P: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`_fill_pages` with `WINDOW` for request `program // blocks` of a batch: the pages
    below its own length (device), then the pages of its rows."""
    q = tl.program_id(0) // blocks
    b = tl.program_id(0) % blocks
    row = R2T + tl.load(SLOTS + q).to(tl.int64) * rstride
    seq = tl.load(SEQ + q).to(tl.int64)
    i = b * BLOCK + tl.arange(0, BLOCK)
    at = q.to(tl.int64) * pstride + i
    known = i.to(tl.int64) * P < seq
    first = tl.load(row + i.to(tl.int64) * P, mask=known, other=0).to(tl.int64)
    f = _page_of(first, P)
    w = _page_of(tl.load(SWA + first, mask=known, other=0).to(tl.int64), P)
    d = _page_of(tl.load(DSWA + first, mask=known, other=0).to(tl.int64), P)
    hit = i < 0
    for r in tl.static_range(ROWS):
        pos = seq + r
        loc = tl.load(row + pos).to(tl.int64)
        if b == 0:
            tl.store(POS + q * ROWS + r, pos)
            tl.store(LOC + q * ROWS + r, loc)
        on = i == pos // P
        hit = hit | on
        f = tl.where(on, _page_of(loc, P), f)
        w = tl.where(on, _page_of(tl.load(SWA + loc).to(tl.int64), P), w)
        d = tl.where(on, _page_of(tl.load(DSWA + loc).to(tl.int64), P), d)
    keep = known | hit
    tl.store(FULL + at, f, mask=keep)
    tl.store(WIN + at, w, mask=keep)
    tl.store(DRAFT + at, d, mask=keep)


def engram_lookback(
    history: torch.Tensor, req_pool_idx: int, out: torch.Tensor
) -> None:
    """The kernel's lookback window `out` `[1, depth]` int32 (column k: the token k + 1
    before the step's first row) from SGLang's Engram history row (oldest first, the
    `n - 1` tokens before the next one: `EngramHasher.history`)."""
    out[0].copy_(history[req_pool_idx].flip(0).to(torch.int32))
