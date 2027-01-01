# SPDX-License-Identifier: Apache-2.0
"""The inputs of the MiniMax-M3.1 gfx942 checks (``check_gfx942.py``): a ``World`` of
requests laid out as SGLang lays a rank's caches out (a request table row, a prefix of
committed tokens in the KV pool, the slots of its verify rows), and the ``Step``s
taken from it. A request's rows, slots and cache contents are the same in every step
it is in, so one request alone and the same request among others, or in another
place of the step, can be compared row for row.

A target-verify step holds 8 rows a request (the bonus token and 7 draft tokens);
row j of a request with a prefix of P tokens sits at position P + j and attends to
P + j + 1 tokens (minimax_sparse/base.py ``_init_linear_verify_metadata``). The draft
block holds 7 rows a request.
"""

import zlib

import torch

HEAD_DIM = 128
NAN = float("nan")


def _seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def rows_input(
    seed,
    name: str,
    req: int,
    rows: int,
    cols: int,
    kind: str = "randn",
    gain: float = 1.0,
) -> torch.Tensor:
    """bf16 [rows, cols] of one request, the same wherever the request is run (CPU
    generator). ``randn``: unit normal; ``unit``: every 128 columns scaled to unit RMS
    (a normed head); ``spiky``: unit normal with one column in 64 times 2^(1..12)."""
    g = torch.Generator().manual_seed(_seed(seed, name, req, kind))
    x = torch.randn(rows, cols, generator=g)
    if kind == "unit":
        h = x.view(rows, cols // HEAD_DIM, HEAD_DIM)
        x = (h / h.pow(2).mean(-1, keepdim=True).sqrt()).reshape(rows, cols)
    elif kind == "spiky":
        hit = torch.rand(rows, cols, generator=g) < 1.0 / 64
        power = torch.randint(1, 13, (rows, cols), generator=g).float()
        x = torch.where(hit, x * torch.exp2(power), x)
    elif kind != "randn":
        raise ValueError(kind)
    return (x * gain).bfloat16()


# ------------------------------------------------------------------ special values
# The values a stage must not smooth over, as bf16 bits: a quiet NaN, a negative
# signalling NaN with a payload, and the infinities.
BITS = {"nan": 0x7FC0, "nanp": 0xFFA5, "inf": 0x7F80, "ninf": 0xFF80}
SPECIALS = ("nan", "nanp", "inf", "ninf", "big", "zero", "negzero", "subnormal")
# where in a row's width the single elements go: one a row, in every part of a wide input
PICKS = (0.03, 0.31, 0.57, 0.83, 0.87, 0.92, 0.97)


def _i16(bits: int) -> int:
    return bits - (1 << 16) if bits >= 0x8000 else bits


def poke(t: torch.Tensor, index, bits: int) -> None:
    """Give one element of a bf16 tensor these bits, in place, through its integer
    view: a NaN keeps its sign and payload."""
    assert t.dtype == torch.bfloat16
    t.view(torch.int16)[index] = _i16(bits)


def spoil_rows(t: torch.Tensor, rows: slice, what: str, seed) -> None:
    """Put the special values ``what`` into the rows ``rows`` (one request's) of a bf16
    [step rows, cols] tensor, in place. ``nan``, ``nanp``, ``inf``, ``ninf``: one
    element in each of 7 rows, at columns spread over the width (with 8 rows a request
    its first row keeps its values); ``big``: one row moved to 2^125 .. 2^126 with its
    signs, finite values whose products and sums leave f32; ``zero``, ``negzero``,
    ``subnormal``: every element of the request's rows."""
    assert t.dtype == torch.bfloat16 and t.dim() == 2
    r0, n = rows.start, rows.stop - rows.start
    cols = t.shape[1]
    if what in BITS:
        for i, f in enumerate(PICKS):
            poke(t, (r0 + (1 + i) % n, min(cols - 1, int(cols * f))), BITS[what])
    elif what == "big":
        row = r0 + n // 2
        x = t[row].float()
        t[row] = (torch.sign(x) * 2.0**125 * (1 + x.abs().clamp(max=1))).bfloat16()
    elif what == "zero":
        t[rows] = 0
    elif what == "negzero":
        t.view(torch.int16)[rows] = _i16(0x8000)
    elif what == "subnormal":
        g = torch.Generator().manual_seed(_seed(seed, "subnormal", cols))
        bits = torch.randint(1, 128, (n, cols), generator=g) - (
            torch.randint(0, 2, (n, cols), generator=g) << 15
        )
        t.view(torch.int16)[rows] = bits.to(torch.int16).to(t.device)
    else:
        raise ValueError(what)


class World:
    """Requests with prefixes of ``prefixes`` committed tokens on one rank.

    ``req_to_token`` int32 [requests + 1 (+ spare), max_kv_len]: a request's row holds
    the pool slot of each of its positions, prefix and step rows (row 0 is SGLang's
    padding row). The pools (``k``, ``v``, ``idx_k``: bf16 [slots, 1, 128]) hold NaN
    everywhere but the prefixes' slots, so a read of a slot nobody wrote shows. With
    ``prefix_slots`` False the prefixes get no slots (a stage that only writes the
    step's rows): the pools then hold the step rows' slots alone.

    ``fill_seed``: the seed of what the pools hold, where it is not the layout's: a
    world of the same table and slots with other values in its pools (another layer's
    caches of the same requests).

    ``table_rows``: the table gets this many rows and the requests its last ones (a
    server's table has a row a running request and SGLang hands its rows out from
    the last on). With enough rows the requests' rows lie past 4 GiB of the table,
    where a 32-bit byte offset from its base does not reach.
    """

    def __init__(
        self,
        prefixes,
        device,
        *,
        seed=0,
        rows_per_req=8,
        page_size=1,
        max_kv_len=None,
        prefix_slots=True,
        table_rows=None,
        fill_seed=None,
    ):
        self.device = torch.device(device)
        self.seed, self.rpr, self.page_size = seed, rows_per_req, page_size
        self.fill = seed if fill_seed is None else fill_seed
        self.prefixes = [int(p) for p in prefixes]
        n = len(self.prefixes)
        longest = max(self.prefixes) + rows_per_req
        self.max_kv_len = (
            int(max_kv_len) if max_kv_len is not None else -(-longest // 128) * 128
        )
        assert self.max_kv_len >= longest
        g = torch.Generator().manual_seed(_seed(seed, "layout"))
        # request table rows: 1.. in a shuffled order, row 0 the padding row
        self.table_row = (torch.randperm(n + 2, generator=g)[:n] + 1).tolist()
        rows = n + 3
        if table_rows:
            assert table_rows >= rows, f"a table of {table_rows} rows for {n} requests"
            # the same shuffled order, counted from the table's last row
            self.table_row = [table_rows - row for row in self.table_row]
            rows = int(table_rows)
        self.req_to_token = torch.zeros(
            (rows, self.max_kv_len), dtype=torch.int32, device=self.device
        )
        # pages of page_size slots, a request's tokens filling its pages in order;
        # page 0 is left out (slot 0 is SGLang's padding slot)
        first = [0 if prefix_slots else p for p in self.prefixes]
        pages_of = [
            -(-(p + rows_per_req) // page_size) - f // page_size
            for p, f in zip(self.prefixes, first)
        ]
        order = torch.randperm(sum(pages_of), generator=g) + 1
        self.slots = (sum(pages_of) + 1) * page_size
        self._slot_of = []
        at = 0
        for r, (p, f) in enumerate(zip(self.prefixes, first)):
            pages = order[at : at + pages_of[r]].to(self.device)
            at += pages_of[r]
            pos = torch.arange(f, p + rows_per_req, device=self.device)
            slot = (
                pages[pos // page_size - f // page_size] * page_size + pos % page_size
            )
            self.req_to_token[self.table_row[r], f : p + rows_per_req] = slot.to(
                torch.int32
            )
            self._slot_of.append(slot)
        self._first = first
        shape = (self.slots, 1, HEAD_DIM)
        self.k = torch.full(shape, NAN, dtype=torch.bfloat16, device=self.device)
        self.v = torch.full(shape, NAN, dtype=torch.bfloat16, device=self.device)
        self.idx_k = torch.full(shape, NAN, dtype=torch.bfloat16, device=self.device)
        if prefix_slots:
            self._fill_prefixes()

    def _fill_prefixes(self):
        """Committed tokens: K and index K as normed heads, V as a projection's output."""
        gd = torch.Generator(device=self.device).manual_seed(_seed(self.fill, "prefix"))
        for r, p in enumerate(self.prefixes):
            slot = self._slot_of[r][:p]
            for at in range(0, p, 1 << 18):
                s = slot[at : at + (1 << 18)]
                for pool, unit in ((self.k, True), (self.idx_k, True), (self.v, False)):
                    x = torch.randn(
                        s.numel(), 1, HEAD_DIM, device=self.device, generator=gd
                    )
                    if unit:
                        x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
                    pool[s] = x.bfloat16()

    def step_slots(self, req: int) -> torch.Tensor:
        """The slots of a request's step rows, int64 [rows a request]."""
        p, f = self.prefixes[req], self._first[req]
        return self._slot_of[req][p - f :].to(torch.int64)

    def fill_step_rows(self) -> None:
        """Give the step rows' slots the K, V and index K a front stage would have
        written (for a stage checked alone)."""
        for r in range(len(self.prefixes)):
            slot = self.step_slots(r)
            self.k[slot] = (
                rows_input(self.fill, "step_k", r, self.rpr, HEAD_DIM, "unit")
                .to(self.device)
                .view(-1, 1, HEAD_DIM)
            )
            self.idx_k[slot] = (
                rows_input(self.fill, "step_idx_k", r, self.rpr, HEAD_DIM, "unit")
                .to(self.device)
                .view(-1, 1, HEAD_DIM)
            )
            self.v[slot] = (
                rows_input(self.fill, "step_v", r, self.rpr, HEAD_DIM, "randn")
                .to(self.device)
                .view(-1, 1, HEAD_DIM)
            )

    def pools(self, names=("k", "v", "idx_k")) -> dict:
        """Fresh copies of the named pools, for one run to read and write."""
        return {n: getattr(self, n).clone() for n in names}

    def step(self, order, pad: int = 0):
        return Step(self, list(order), pad)


# the per-step tensors a captured graph reads from fixed buffers
STEP_TENSORS = (
    "seq_lens",
    "req_pool_indices",
    "positions",
    "row_seq_lens",
    "row_req",
    "out_cache_loc",
)


class Step:
    """The requests ``order`` of a world as one step: per-row positions, attended
    lengths, request table rows and cache slots, as the verify graph's buffers hold
    them (int64; runner_utils/buffers.py ``DecodeInputBuffers``).

    ``pad`` trailing requests are padding, as a graph replayed below its batch size
    has them: request table row 0, the fill length 1, cache slot 0 and position 0 for
    every row (decode_cuda_graph_runner.py; memory_pool.py's padding row and slot).
    ``valid_rows`` counts the rows before them.
    """

    def __init__(self, world: World, order, pad: int = 0):
        self.world, self.order, self.pad = world, order, pad
        w, dev = world, world.device
        self.reqs = len(order) + pad
        self.rows = self.reqs * w.rpr
        self.valid_rows = len(order) * w.rpr
        j = torch.arange(w.rpr, device=dev, dtype=torch.int64)
        prefix = torch.tensor(
            [w.prefixes[r] for r in order] + [1] * pad, device=dev, dtype=torch.int64
        )
        self.seq_lens = prefix  # per request: the committed prefix
        self.req_pool_indices = torch.tensor(
            [w.table_row[r] for r in order] + [0] * pad, device=dev, dtype=torch.int64
        )
        self.positions = (prefix[:, None] + j[None, :]).reshape(-1).contiguous()
        self.positions[self.valid_rows :] = 0
        self.row_seq_lens = (prefix[:, None] + j[None, :] + 1).reshape(-1).contiguous()
        self.row_req = self.req_pool_indices.repeat_interleave(w.rpr).contiguous()
        slots = [w.step_slots(r) for r in order] + [
            torch.zeros(pad * w.rpr, dtype=torch.int64, device=dev)
        ]
        self.out_cache_loc = torch.cat(slots).contiguous()
        self.req_to_token = w.req_to_token
        self.max_kv_len = w.max_kv_len
        self.page_size = w.page_size

    def rows_of(self, place: int) -> slice:
        """The rows of the request at ``place`` of this step."""
        return slice(place * self.world.rpr, (place + 1) * self.world.rpr)

    def place_of(self, req: int) -> int:
        return self.order.index(req)

    def input(
        self, name: str, cols: int, kind: str = "randn", gain: float = 1.0
    ) -> torch.Tensor:
        """bf16 [rows, cols]: each request's own rows, in the step's order; a padding
        request's rows are other values in every step (what a replay leaves there)."""
        w = self.world
        parts = [
            rows_input(w.seed, name, r, w.rpr, cols, kind, gain) for r in self.order
        ]
        parts += [
            rows_input(w.seed, name, f"pad{i}of{self.reqs}", w.rpr, cols, kind, gain)
            for i in range(self.pad)
        ]
        return torch.cat(parts).to(w.device).contiguous()


def small_weight(seed, name: str, n: int, device, std: float = 0.1) -> torch.Tensor:
    """A Gemma norm weight (the model multiplies by 1 + weight), bf16 [n]."""
    g = torch.Generator().manual_seed(_seed(seed, name))
    return (torch.randn(n, generator=g) * std).bfloat16().to(device)
