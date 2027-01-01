# SPDX-License-Identifier: Apache-2.0
"""Host side of the DSpark draft's launches on gfx942: the compiled kernels, their
scratch and epoch blocks per row count of one TP rank, and the build-time check that
every launch stays resident.

``DraftLayerRunner``: a draft step, six launches (``draft_layer.py``): the entry
(layer 0's front) and one a layer, each from the layer's attention to the next
layer's q / k / v across the TP ranks.

``DraftRunner``: the draft KV write (``draft_kv.py``), one launch after a verify step
on one GPU (the ``fc`` projection and its gather stay SGLang's).

A step's tensors are passed by address at every call; what a launch keeps is built
here once: the kernels, the scratch, the epoch blocks, the address tables and the
buffers a step's launches hand each other, for every covered width.

A launch reads and writes by its key's shapes and a call's counts, not by the sizes
of the tensors behind the addresses it is given, so a tensor that holds less is read
or written past its end on the card. Every launch is therefore held on the host to
``launch_bytes`` / ``kv_launch_bytes`` first: a buffer that holds less raises here
and nothing is launched. What the host cannot see is the other ranks' peer buffers
(every rank builds its own with ``peer_buffer``, the same bytes) and, where the
caller gives only its address, this rank's (``sym_bytes``).
"""

from __future__ import annotations

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only

from . import draft_kv, draft_layer, fp8
from .layer import assert_resident
from .layout import peer_bytes
from .stages.mlp import TABLE_WORDS

LAYERS = draft_kv.LAYERS
QPR, VPR = draft_layer.QPR, draft_kv.VPR
D = draft_layer.D


def epoch_block(device: torch.device, deadline_s: float) -> torch.Tensor:
    """A launch family's guard block (``common.guard``): word 0 the step, then every
    wait's deadline."""
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return epoch


def kv_rows(rows: int) -> int:
    """The verify rows of a step whose draft block has ``rows`` rows."""
    return rows // QPR * VPR


def _dense(t, dtype, *shape) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.is_contiguous()
        and (not shape or tuple(t.shape) == shape)
    )


# ---------------------------------------------------------------- what a launch reads
KV_ROW = D * 2  # bytes of a pool row
ROPE_ROW = draft_layer.ROT * 4  # of a row of the rotary cache


def _held(t) -> int:
    """The bytes a tensor holds from its first element on."""
    return t.numel() * t.element_size()


def _said(t) -> str:
    return f"{tuple(t.shape)}, {t.dtype}" if isinstance(t, torch.Tensor) else repr(t)


def _fp8_bytes(shape) -> tuple[int, int]:
    """The bytes of an FP8 block-scale weight ``[n, k]`` and of its f32 scales, one
    a 128 x 128 block."""
    return shape.n * shape.k, (shape.n // fp8.BLOCK) * (shape.k // fp8.BLOCK) * 4


def _launch_name(key) -> str:
    if isinstance(key, draft_layer.DraftEntryBuild):
        return draft_layer.entry_name(key)
    return draft_layer.kernel_name(key)


def _reads_front(key) -> bool:
    """Whether a launch of ``key`` runs a layer's front (its q / k / v projection,
    head norms and RoPE): the entry, and a layer's launch but the last."""
    return isinstance(key, draft_layer.DraftEntryBuild) or key.tail == "front"


def weight_bytes(key) -> dict[str, int]:
    """The bytes a launch of ``key`` (``DraftLayerBuild`` or ``DraftEntryBuild``)
    reads of the addresses of its table (``draft_layer.WEIGHTS``) whose size the key
    fixes; an address it does not read is not in it. The pools and the rotary cache
    are read by a call's row counts: ``row_bytes``."""
    hidden = draft_layer.HIDDEN
    need = {"norm2_w": hidden * 2}
    if isinstance(key, draft_layer.DraftLayerBuild):
        need["wo"], need["wos"] = _fp8_bytes(draft_layer.OPROJ)
        need["norm_w"] = hidden * 2
        need["w_gu"], need["s_gu"] = _fp8_bytes(draft_layer.DENSE.up)
        need["w_dn"], need["s_dn"] = _fp8_bytes(draft_layer.DENSE.down)
        need["sig"] = TABLE_WORDS * 4
    if _reads_front(key):
        need["w_qkv"], need["s_qkv"] = _fp8_bytes(draft_layer.QKV)
        need["q_w"] = need["k_w"] = D * 2
    return need


def row_bytes(key) -> dict[str, tuple[str, int]]:
    """The addresses of the table a launch of ``key`` reads or writes by rows: name
    -> (the count of a call that bounds the rows, ``"slots"`` or ``"max_pos"``, the
    bytes of a row). The kernel keeps every row index below that count."""
    need = {}
    if isinstance(key, draft_layer.DraftLayerBuild):
        need["k_cache"] = need["v_cache"] = ("slots", KV_ROW)
    if _reads_front(key):
        need["rope"] = ("max_pos", ROPE_ROW)
    return need


def launch_bytes(key, slots: int = 1, max_pos: int = 1) -> dict:
    """Every buffer a launch of ``key`` is given -> the bytes it must hold: the
    step's tensors and what the runner builds by the key, the table's addresses by
    ``weight_bytes`` and ``row_bytes`` at a call's ``slots`` and ``max_pos``.
    ``r2t`` is read inside the rows and columns the call names: it has no size of
    the key's (``0``: at least a row and a column)."""
    s, hidden, bf = key.rows, draft_layer.HIDDEN, 2
    words = len(draft_layer.WEIGHTS) * 8
    need = {name: n for name, n in weight_bytes(key).items()}
    counts = {"slots": slots, "max_pos": max_pos}
    for name, (count, row) in row_bytes(key).items():
        need[name] = counts[count] * row
    need["positions"] = s * 8
    need["wtab"] = words
    need["epoch"] = draft_layer.EPOCH_WORDS * 4
    if isinstance(key, draft_layer.DraftEntryBuild):
        need["x"] = s * hidden * bf
        need["out"] = s * draft_layer.QKV_N * bf
        need["scratch"] = draft_layer.entry_scratch_bytes(s)
        return need
    width = draft_layer.QKV_N if key.tail == "front" else hidden
    need["qkv"] = s * draft_layer.QKV_N * bf
    need["res_in"] = need["res_out"] = s * hidden * bf
    need["out"] = s * width * bf
    need["r2t"] = 0
    need["seq_lens"] = need["req_pool_indices"] = s // QPR * 8
    need["out_loc"] = s * 8
    need["scratch"] = draft_layer.scratch_bytes(s)
    need["sym"] = peer_bytes(key.tp)
    need["peers"] = key.tp * 8
    return need


def check_table(key, held, slots: int = 1, max_pos: int = 1) -> None:
    """Raise unless the tensors behind a table's addresses (``held``: name -> the
    bytes of the tensor bound to it, None for a table the runner did not build)
    hold what a launch of ``key`` reads of them at these ``slots`` and ``max_pos``."""
    name = _launch_name(key)
    if held is None:
        raise ValueError(
            f"{name}: an address table this runner did not build (DraftLayerRunner."
            "table / bind): the bytes behind its addresses are not known"
        )
    need = dict(weight_bytes(key))
    counts = {"slots": int(slots), "max_pos": int(max_pos)}
    for wname, (count, row) in row_bytes(key).items():
        if counts[count] < 1:
            raise ValueError(
                f"{name}: {count} is {counts[count]}, not a row of {wname}"
            )
        need[wname] = counts[count] * row
    for wname, n in need.items():
        have = held.get(wname)
        if have is None:
            raise ValueError(f"{name} reads {n} bytes of {wname}, which is not bound")
        if have < n:
            raise ValueError(f"{name} reads {n} bytes of {wname}, which holds {have}")


def kv_layer_bytes() -> dict[int, int]:
    """The bytes the KV write launch reads of a draft layer's tensors whose size is
    fixed, by their column of its table (``draft_kv.LT_*``): the q / k / v
    projection's weight (it takes its K and V columns, the last ones) and scales,
    the K head norm's weight. The pools (``LT_KPOOL``, ``LT_VPOOL``) are written by
    a call's ``slots`` rows of ``KV_ROW`` bytes."""
    w, ws = _fp8_bytes(draft_kv.SH)
    return {draft_kv.LT_W: w, draft_kv.LT_WS: ws, draft_kv.LT_KNORM: D * 2}


def kv_launch_bytes(rows: int, slots: int = 1, positions: int = 1) -> dict:
    """Every buffer the KV write launch of ``rows`` verify rows is given -> the
    bytes it must hold, at a call's ``slots`` pool rows and ``positions`` rows of
    the rotary cache; a layer's tensors by ``kv_layer_bytes``."""
    need = {
        "x": rows * draft_kv.HIDDEN * 2,
        "hnorm_w": draft_kv.HIDDEN * 2,
        "ltab": LAYERS * draft_kv.LT_COLS * 8,
        "cos_sin": positions * draft_kv.ROT * 4,
        "positions": rows * 8,
        "locs": rows * 8,
        "commit_lens": rows // VPR * 4,
        "scratch": draft_kv.scratch_bytes(rows),
        "epoch": guard.GUARD_WORDS * 4,
        "pool_k": slots * KV_ROW,
        "pool_v": slots * KV_ROW,
    }
    names = {draft_kv.LT_W: "w_qkv", draft_kv.LT_WS: "s_qkv", draft_kv.LT_KNORM: "k_w"}
    for col, n in kv_layer_bytes().items():
        need[names[col]] = n
    return need


def check_kv_layers(layers) -> int:
    """Raise unless ``layers`` ((qkv weight, its block scales, K norm weight, pool
    K, pool V) of each draft layer) hold what the KV write launch reads of them
    (``kv_layer_bytes``); the rows every layer's K and V pool holds."""
    if len(layers) != LAYERS or any(len(row) != draft_kv.LT_COLS for row in layers):
        raise ValueError(
            f"the draft KV write takes {draft_kv.LT_COLS} tensors of each of "
            f"{LAYERS} layers, not {[len(row) for row in layers]}"
        )
    names = {draft_kv.LT_W: "the qkv weight", draft_kv.LT_WS: "its scales"}
    names[draft_kv.LT_KNORM] = "the K norm weight"
    need = kv_layer_bytes()
    rows = None
    for i, row in enumerate(layers):
        for col, t in enumerate(row):
            if not (isinstance(t, torch.Tensor) and t.is_contiguous()):
                raise ValueError(
                    f"the draft KV write: layer {i}'s tensor {col} is {_said(t)}, "
                    "not a contiguous tensor"
                )
        for col, n in need.items():
            if _held(row[col]) < n:
                raise ValueError(
                    f"the draft KV write reads {n} bytes of layer {i}'s {names[col]}, "
                    f"which holds {_held(row[col])} ({_said(row[col])})"
                )
        for col in (draft_kv.LT_KPOOL, draft_kv.LT_VPOOL):
            have = _held(row[col]) // KV_ROW
            rows = have if rows is None else min(rows, have)
    return rows


def check_kv_call(
    built, x, hnorm_w, cos_sin, positions, locs, commit_lens, slots, pool_rows
) -> None:
    """Raise unless a call of the KV write launch gives it what it reads and writes
    (``kv_launch_bytes``). ``built``: the verify row counts a launch is built for;
    ``pool_rows``: the rows the bound layers' pools hold (``check_kv_layers``)."""
    what = "the draft KV write"
    if not (isinstance(x, torch.Tensor) and x.dim() == 2 and x.shape[0] in built):
        raise ValueError(
            f"{what}: x is {_said(x)}; launches are built for {sorted(built)} rows"
        )
    r = int(x.shape[0])
    if not _dense(x, torch.bfloat16, r, draft_kv.HIDDEN):
        raise ValueError(
            f"{what}: x is {_said(x)}, not contiguous bf16 [{r}, {draft_kv.HIDDEN}]"
        )
    if not (_dense(hnorm_w, torch.bfloat16) and _held(hnorm_w) >= draft_kv.HIDDEN * 2):
        raise ValueError(f"{what}: hidden_norm's weight is {_said(hnorm_w)}")
    if not (
        _dense(cos_sin, torch.float32)
        and cos_sin.dim() == 2
        and cos_sin.shape[0] >= 1
        and cos_sin.shape[1] == draft_kv.ROT
    ):
        raise ValueError(f"{what}: the rotary cache is {_said(cos_sin)}")
    for name, t, dtype, n in (
        ("positions", positions, torch.int64, r),
        ("locs", locs, torch.int64, r),
        ("commit_lens", commit_lens, torch.int32, r // VPR),
    ):
        if not (_dense(t, dtype) and t.numel() >= n):
            raise ValueError(
                f"{what}: {name} is {_said(t)}, not {n} contiguous {dtype}"
            )
    if not 1 <= int(slots) <= pool_rows:
        raise ValueError(
            f"{what} writes pool rows below {slots}; the bound layers' pools hold "
            f"{pool_rows}"
        )


class DraftRunner:
    """One rank's draft KV write launches for the draft rows ``widths`` (7 a
    request; the verify step they follow has 8)."""

    def __init__(self, device: torch.device, widths, deadline_s: float):
        self.device, self.widths = device, tuple(widths)
        self.kv_epoch = epoch_block(device, deadline_s)
        self.ltab = torch.zeros(
            (LAYERS, draft_kv.LT_COLS), dtype=torch.int64, device=device
        )
        self._bound = None
        self._pool_rows = 0  # rows every bound layer's K and V pool holds
        self.budget: dict[str, dict] = {}
        # by verify rows: the launch, and the compiled function a step calls (warm)
        self._kv, self._kv_step, self._kv_scratch = {}, {}, {}
        for s in self.widths:
            r = kv_rows(s)
            kkey = draft_kv.DraftKvBuild(rows=r, launches=1)
            launch = draft_kv.build_draft_kv(kkey)
            # the launch has no pass that returns before it reads its tensors, so
            # it is only compiled here: warm() runs it on tensors of its own
            compile_only(launch)
            self._kv[r] = launch
            name = draft_kv.kernel_name(kkey)
            self.budget[name] = assert_resident(launch, name)
            assert r + draft_kv.PROJ_TASKS + draft_kv.store_tasks(r) <= BLOCKS
            self._kv_scratch[r] = torch.zeros(
                draft_kv.scratch_bytes(r), dtype=torch.uint8, device=device
            )

    def warm(self, layers, hnorm_w) -> None:
        """Load every launch and run it once where it stores nothing a step reads (no
        committed row), so that the first step's launch only launches, and keep the
        compiled function the steps call. ``layers``: (qkv weight, its scales, K norm
        weight) of each draft layer; ``hnorm_w``: ``hidden_norm.weight``."""
        import flydsl.compiler as flyc

        dev = self.device
        pool = torch.zeros((8, 1, D), dtype=torch.bfloat16, device=dev)
        cos_sin = torch.zeros((1, draft_kv.ROT), dtype=torch.float32, device=dev)
        bound, pool_rows = self._bound, self._pool_rows
        self.bind_layers([(w, ws, kn, pool, pool) for w, ws, kn in layers])
        for s in self.widths:
            r = kv_rows(s)
            x = torch.zeros((r, draft_kv.HIDDEN), dtype=torch.bfloat16, device=dev)
            rloc = torch.zeros(r, dtype=torch.int64, device=dev)
            commit = torch.zeros(r // VPR, dtype=torch.int32, device=dev)
            if r not in self._kv_step:
                # FlyDSL's compile on the launch the build compiled: its code loaded
                # and the function of the launch's fast call (None in a compile-only
                # process). Whether it also launches, as a first call does, does not
                # matter here: the next line launches, and nothing is stored
                args = self._kv_args(x, hnorm_w, cos_sin, rloc, rloc, commit, 8)
                step = flyc.compile(self._kv[r], *args)
                if step is not None:
                    self._kv_step[r] = step
            self.write_kv(x, hnorm_w, cos_sin, rloc, rloc, commit, 8)
        torch.cuda.synchronize(dev)
        self._bound, self._pool_rows = bound, pool_rows
        bad = {k: v for k, v in self.errors().items() if v}
        if bad:
            raise RuntimeError(f"the draft KV write's warm-up left error words: {bad}")

    def errors(self) -> dict[str, int]:
        """The guard's sticky error words: all zero unless a wait failed."""
        e = self.kv_epoch.cpu()
        return {
            "kv.deadline": int(e[guard.ERR_DEADLINE]),
            "kv.fault": int(e[guard.ERR_FAULT]),
        }

    # ------------------------------------------------------------ the KV write
    def bind_layers(self, layers) -> None:
        """``layers``: (qkv weight, its block scales, K norm weight, pool K, pool V)
        of each draft layer, the tensors SGLang holds. Their addresses fill the
        launch's table; the caller keeps the tensors alive. A tensor that holds less
        than the launch reads of it (``kv_layer_bytes``) raises, and nothing is
        bound."""
        self._pool_rows = check_kv_layers(layers)
        table = torch.tensor(
            [[t.data_ptr() for t in row] for row in layers], dtype=torch.int64
        )
        self.ltab.copy_(table)
        self._bound = layers

    def write_kv(self, x, hnorm_w, cos_sin, positions, locs, commit_lens, slots: int):
        """The draft KV write (``draft_kv.build_draft_kv``): x bf16 [rows, 6144], the
        gathered ``fc`` projection; positions, locs int64 a row; commit_lens int32 a
        request; ``slots``: the pool's rows. A buffer that holds less than the launch
        reads or writes of it (``kv_launch_bytes``) raises, and nothing is launched."""
        args = self._kv_args(x, hnorm_w, cos_sin, positions, locs, commit_lens, slots)
        step = self._kv_step.get(x.shape[0])
        if step is None:
            # not warmed: the launch itself, which looks its compiled code up
            self._kv[x.shape[0]](*args[:-1], stream=args[-1])
        else:
            step(*args)

    def _kv_args(self, x, hnorm_w, cos_sin, positions, locs, commit_lens, slots):
        """A KV write's arguments, the stream last, once every buffer holds what the
        launch reads and writes of it; the epoch block's step word moves on."""
        if self._bound is None:
            raise ValueError("the draft KV write: bind_layers first")
        check_kv_call(
            self._kv,
            x,
            hnorm_w,
            cos_sin,
            positions,
            locs,
            commit_lens,
            slots,
            self._pool_rows,
        )
        r = x.shape[0]
        self.kv_epoch[:1].add_(1)
        return (
            x.data_ptr(),
            hnorm_w.data_ptr(),
            self.ltab.data_ptr(),
            cos_sin.data_ptr(),
            cos_sin.shape[0],
            positions.data_ptr(),
            locs.data_ptr(),
            commit_lens.data_ptr(),
            slots,
            self._kv_scratch[r].data_ptr(),
            self.kv_epoch.data_ptr(),
            0,
            torch.cuda.current_stream(),
        )


def peer_buffer(tp: int, rank: int, group, device: torch.device) -> PeerBuffer:
    """The buffer the ``tp`` ranks' layer launches exchange their partials through
    (``layout.peer_bytes``). A collective call: every rank builds its own, in the
    same order; ``group``: their CPU (gloo) group, None at TP 1."""
    return PeerBuffer(peer_bytes(tp), group, rank, tp, device)


def layer_table(addresses: dict, device: torch.device) -> torch.Tensor:
    """A draft layer's addresses as its launch reads them (``draft_layer.WEIGHTS``):
    int64 on the device. ``addresses``: name -> tensor (its ``data_ptr``) or int; a
    missing name is 0 (what a "final" launch never reads). The caller keeps the
    tensors alive."""
    unknown = set(addresses) - set(draft_layer.WEIGHTS)
    assert not unknown, unknown
    row = []
    for name in draft_layer.WEIGHTS:
        v = addresses.get(name, 0)
        row.append(v.data_ptr() if isinstance(v, torch.Tensor) else int(v))
    return torch.tensor(row, dtype=torch.int64, device=device)


class DraftLayerRunner:
    """One rank's draft layer launches: a kernel per row count and tail, a scratch
    region per row count, their epoch block and the build-time check that every
    launch stays resident.

    ``sym``: this rank's peer buffer (``layout.peer_bytes``), its address;
    ``sym_bytes``: the bytes it holds, where the caller knows them (a buffer that
    holds less raises); ``peers``: every rank's address, int64 on the device. The
    kernels move the epoch on themselves, so every rank that runs the same launches
    agrees on it; runners on one peer buffer must share ``epoch``. ``build``:
    ``DraftLayerBuild``'s fields but the width, the TP size and the tail."""

    def __init__(
        self,
        tp: int,
        rank: int,
        sym: int,
        peers: torch.Tensor,
        device: torch.device,
        widths=draft_layer.WIDTHS,
        tails=draft_layer.TAILS,
        epoch: torch.Tensor | None = None,
        deadline_s: float = 60.0,
        sym_bytes: int | None = None,
        **build,
    ) -> None:
        self.tp, self.rank, self.sym, self.peers = tp, rank, sym, peers
        self.device, self.widths, self.tails = device, tuple(widths), tuple(tails)
        if not (_dense(peers, torch.int64) and peers.numel() >= tp):
            raise ValueError(
                f"the draft layer launches read {tp} peer addresses; peers is "
                f"{_said(peers)}"
            )
        if sym_bytes is not None and sym_bytes < peer_bytes(tp):
            raise ValueError(
                f"the draft layer launches exchange {peer_bytes(tp)} bytes a rank; "
                f"this rank's peer buffer holds {sym_bytes}"
            )
        if epoch is not None and not (
            _dense(epoch, torch.int32) and epoch.numel() >= draft_layer.EPOCH_WORDS
        ):
            raise ValueError(
                f"the draft layer launches' epoch block is {draft_layer.EPOCH_WORDS} "
                f"int32; epoch is {_said(epoch)}"
            )
        fault = guard.fault_injection(rank)
        if fault is not None:
            build = {"fault_site": fault[0], "fault_after": fault[1], **build}
        self.keys = {
            (s, tail): draft_layer.DraftLayerBuild(rows=s, tp=tp, tail=tail, **build)
            for s in self.widths
            for tail in self.tails
        }
        if epoch is None:
            epoch = torch.zeros(
                draft_layer.EPOCH_WORDS, dtype=torch.int32, device=device
            )
        self.epoch = epoch
        self.set_deadline(deadline_s)
        # the hand-off regions, uncached as the peer buffer is
        self._scratch = {
            s: PeerBuffer(draft_layer.scratch_bytes(s), None, rank, 1, device)
            for s in self.widths
        }
        self.scratch = {s: buf.bytes for s, buf in self._scratch.items()}
        self._launch = {
            k: draft_layer.build_draft_layer(key) for k, key in self.keys.items()
        }
        # the step's first launch (layer 0's front), on this GPU alone
        entry = ("stop", "drop_mark", "fault_site", "fault_after")
        self.entry_keys = {
            s: draft_layer.DraftEntryBuild(
                rows=s, **{k: v for k, v in build.items() if k in entry}
            )
            for s in self.widths
        }
        self._entry_scratch = {
            s: PeerBuffer(draft_layer.entry_scratch_bytes(s), None, rank, 1, device)
            for s in self.widths
        }
        self._entry_launch = {
            s: draft_layer.build_draft_entry(key) for s, key in self.entry_keys.items()
        }
        self._entry: dict = {}
        self._compiled: dict = {}
        self.budget: dict[str, dict] = {}
        # a step's address tables (``layer_table``): the entry's, then a layer's
        # each; the launches read them at every step, ``bind`` fills them
        n = len(draft_layer.WEIGHTS)
        self.tables = torch.zeros((1 + LAYERS, n), dtype=torch.int64, device=device)
        self._bound: dict = {}
        # the tables this runner built, by their address: (the table, name -> the
        # bytes of the tensor bound to it, the tensors); a launch reads only such a
        # table
        self._tables: dict[int, tuple] = {}
        # what a step's launches hand each other, a width: q | block K | block V of
        # the layer a launch attends (two, alternating), the residual (two), and
        # the final norm's rows
        bf16, hidden = torch.bfloat16, draft_layer.HIDDEN
        self.bufs = {
            s: {
                "qkv": [
                    torch.zeros((s, draft_layer.QKV_N), dtype=bf16, device=device)
                    for _ in range(2)
                ],
                "res": [
                    torch.zeros((s, hidden), dtype=bf16, device=device)
                    for _ in range(2)
                ],
                "out": torch.zeros((s, hidden), dtype=bf16, device=device),
            }
            for s in self.widths
        }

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

    # ------------------------------------------------------------ the host's checks
    @staticmethod
    def _width(t, built, what: str) -> int:
        """The rows of a step tensor ``t``, which a launch must be built for."""
        s = int(t.shape[0]) if isinstance(t, torch.Tensor) and t.dim() >= 1 else None
        if s not in built:
            raise ValueError(
                f"{what}: {_said(t)}; launches are built for {sorted(built)} rows"
            )
        return s

    @staticmethod
    def _tensor(key, name, t, dtype, *shape, at_least: int = 0) -> None:
        """Raise unless ``t`` is a contiguous tensor of ``dtype`` and ``shape`` (or
        of ``at_least`` elements), what a launch of ``key`` reads or writes of it."""
        if not (_dense(t, dtype, *shape) and t.numel() >= at_least):
            want = list(shape) if shape else f"{at_least} or more"
            raise ValueError(
                f"{_launch_name(key)}: {name} is {_said(t)}, not contiguous {dtype} "
                f"{want}"
            )

    def table(self, addresses: dict) -> torch.Tensor:
        """``layer_table`` of ``addresses`` for this runner's launches: a table whose
        tensors' sizes a launch can hold to what it reads. The runner keeps the
        table and its tensors alive."""
        t = layer_table(addresses, self.device)
        self._note(t, addresses)
        return t

    def _note(self, table, addresses: dict) -> None:
        """Remember what a table's addresses are: the bytes behind each, and the
        tensors themselves. A graph replay reads the table with no host code in
        between, so a tensor a table names must stay allocated until the table is
        bound again, whatever its owner did with it since."""
        held = {
            name: _held(v)
            for name, v in addresses.items()
            if isinstance(v, torch.Tensor)
        }
        self._tables[table.data_ptr()] = (table, held, dict(addresses))

    def _held_of(self, wtab):
        """name -> bytes behind a table's addresses, or None for a table this runner
        did not build."""
        got = (
            self._tables.get(wtab.data_ptr())
            if isinstance(wtab, torch.Tensor)
            else None
        )
        return None if got is None else got[1]

    def held(self, row: int, name: str) -> int:
        """The bytes of the tensor table ``row`` holds for ``name`` (0: none bound)."""
        return (self._held_of(self.tables[row]) or {}).get(name, 0)

    def _args(self, s, tensors, ints, wtab, mode):
        qkv, res_in, res_out, out, r2t, seq_lens, rpi, out_loc, positions = tensors
        slots, max_pos = ints
        return (
            qkv.data_ptr(),
            res_in.data_ptr(),
            res_out.data_ptr(),
            out.data_ptr(),
            r2t.data_ptr(),
            r2t.shape[0],
            r2t.shape[1],
            seq_lens.data_ptr(),
            rpi.data_ptr(),
            out_loc.data_ptr(),
            positions.data_ptr(),
            slots,
            max_pos,
            wtab.data_ptr(),
            self.scratch[s].data_ptr(),
            self.sym,
            self.peers.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            mode,
            torch.cuda.current_stream(),
        )

    def warm(self) -> None:
        """Compile every launch and refuse one that would not stay resident (its
        registers and stack are known only once it is compiled); then load it (a
        launch that returns at once)."""
        import flydsl.compiler as flyc

        dummy = torch.zeros((1, 16), dtype=torch.int32, device=self.device)
        wtab = torch.zeros(
            len(draft_layer.WEIGHTS), dtype=torch.int64, device=self.device
        )
        for k, key in self.keys.items():
            if k in self._compiled:
                continue
            name = draft_layer.kernel_name(key)
            compile_only(self._launch[k])
            self.budget[name] = assert_resident(self._launch[k], name)
            args = self._args(k[0], [dummy] * 9, (1, 1), wtab, 0)
            self._compiled[k] = flyc.compile(self._launch[k], *args)
        for s, key in self.entry_keys.items():
            if s in self._entry:
                continue
            name = draft_layer.entry_name(key)
            compile_only(self._entry_launch[s])
            self.budget[name] = assert_resident(self._entry_launch[s], name)
            args = self._entry_args(s, dummy, dummy, dummy, 1, wtab, 0)
            self._entry[s] = flyc.compile(self._entry_launch[s], *args)

    def _entry_args(self, s, x, out, positions, max_pos, wtab, mode):
        return (
            x.data_ptr(),
            out.data_ptr(),
            positions.data_ptr(),
            max_pos,
            wtab.data_ptr(),
            self._entry_scratch[s].bytes.data_ptr(),
            self.epoch.data_ptr(),
            mode,
            torch.cuda.current_stream(),
        )

    def entry(self, x, out, positions, max_pos: int, wtab) -> None:
        """The step's first launch (``draft_layer.build_draft_entry``): ``x`` bf16 [S,
        6144], the block's embeddings (also layer 0's residual); ``out`` bf16 [S,
        2304], layer 0's q | block K | block V; ``wtab``: layer 0's ``layer_table``
        (its ``norm2_w``, ``w_qkv``, ``s_qkv``, ``q_w``, ``k_w``, ``rope``)."""
        s = self._width(x, self._entry, "the draft entry launch")
        bf16 = torch.bfloat16
        key = self.entry_keys[s]
        self._tensor(key, "x", x, bf16, s, draft_layer.HIDDEN)
        self._tensor(key, "out", out, bf16, s, draft_layer.QKV_N)
        self._tensor(key, "positions", positions, torch.int64, at_least=s)
        check_table(key, self._held_of(wtab), max_pos=max_pos)
        self._entry[s](*self._entry_args(s, x, out, positions, max_pos, wtab, 1))

    def entry_region(self, s: int, name: str) -> torch.Tensor:
        """A view of a scratch region of the width's last entry launch (the tests)."""
        off, nbytes = draft_layer.entry_scratch_layout(s)[name]
        return self._entry_scratch[s].bytes[off : off + nbytes]

    def __call__(
        self,
        tail: str,
        qkv,
        res_in,
        res_out,
        out,
        r2t,
        seq_lens,
        rpi,
        out_loc,
        positions,
        slots: int,
        max_pos: int,
        wtab,
    ) -> None:
        """One layer launch (``draft_layer.build_draft_layer``): ``qkv`` bf16 [S,
        2304], this layer's q | block K | block V; ``res_in`` -> ``res_out`` bf16 [S,
        6144], the residual; ``out``: the next layer's qkv ("front") or the final
        norm's rows, bf16 [S, 6144] ("final"); ``r2t``, ``seq_lens``, ``rpi``,
        ``out_loc``, ``positions``: SGLang's step tensors; ``wtab``: the layer's
        ``layer_table``."""
        built = {s for s, t in self._compiled if t == tail}
        s = self._width(qkv, built, f"the draft layer launch ({tail})")
        key = self.keys[(s, tail)]
        hidden = draft_layer.HIDDEN
        width = draft_layer.QKV_N if tail == "front" else hidden
        bf16 = torch.bfloat16
        self._tensor(key, "qkv", qkv, bf16, s, draft_layer.QKV_N)
        self._tensor(key, "out", out, bf16, s, width)
        self._tensor(key, "res_in", res_in, bf16, s, hidden)
        self._tensor(key, "res_out", res_out, bf16, s, hidden)
        if not (
            _dense(r2t, torch.int32)
            and r2t.dim() == 2
            and r2t.shape[0] >= 1
            and r2t.shape[1] >= 1
        ):
            raise ValueError(
                f"{draft_layer.kernel_name(key)}: req_to_token is {_said(r2t)}, not a "
                "contiguous int32 table of at least a row and a column"
            )
        reqs = s // QPR
        for name, t, n in (
            ("seq_lens", seq_lens, reqs),
            ("req_pool_indices", rpi, reqs),
            ("out_loc", out_loc, s),
            ("positions", positions, s),
        ):
            self._tensor(key, name, t, torch.int64, at_least=n)
        check_table(key, self._held_of(wtab), slots, max_pos)
        tensors = (qkv, res_in, res_out, out, r2t, seq_lens, rpi, out_loc, positions)
        self._compiled[(s, tail)](*self._args(s, tensors, (slots, max_pos), wtab, 1))

    # ------------------------------------------------------------ a draft step
    @staticmethod
    def step_refusal(rows: int, positions, r2t, seq_lens, rpi, out_loc) -> str | None:
        """Why the launches cannot read a step's tensors as they are, or None."""
        if not (
            isinstance(r2t, torch.Tensor)
            and r2t.dtype == torch.int32
            and r2t.dim() == 2
            and r2t.is_contiguous()
        ):
            return f"req_to_token {getattr(r2t, 'dtype', None)}"
        reqs = rows // QPR
        for name, t, n in (
            ("positions", positions, rows),
            ("seq_lens", seq_lens, reqs),
            ("req_pool_indices", rpi, reqs),
            ("out_cache_loc", out_loc, rows),
        ):
            if not (_dense(t, torch.int64) and t.numel() >= n):
                return f"{name} {None if t is None else (t.dtype, tuple(t.shape))}"
        return None

    @staticmethod
    def pool_refusal(k_cache, v_cache) -> str | None:
        """Why the launches cannot read a layer's KV pool as it is, or None: bf16
        rows of one head, K and V alike."""
        for name, t in (("K pool", k_cache), ("V pool", v_cache)):
            if not (
                isinstance(t, torch.Tensor)
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.dim() == 3
                and tuple(t.shape[1:]) == (1, D)
                and t.shape[0] == k_cache.shape[0]
                and t.data_ptr() % 16 == 0
            ):
                shape = tuple(getattr(t, "shape", ()))
                return f"{name} {getattr(t, 'dtype', None)} {shape}"
        return None

    def bind(self, row: int, addresses: dict) -> None:
        """Fill table ``row`` (0: the entry's, 1 + i: draft layer i's) with the
        addresses a launch reads (``layer_table``). The runner keeps the tensors
        alive until the row is bound again. Not during a graph capture: the write
        is the host's."""
        key = {
            name: (v.data_ptr() if isinstance(v, torch.Tensor) else int(v))
            for name, v in addresses.items()
        }
        sizes = {
            name: _held(v)
            for name, v in addresses.items()
            if isinstance(v, torch.Tensor)
        }
        if self._bound.get(row) == key and self._held_of(self.tables[row]) == sizes:
            return
        self.tables[row].copy_(layer_table(addresses, self.device))
        self._bound[row] = key
        self._note(self.tables[row], addresses)

    def bound(self, row: int, name: str) -> int:
        """The address table ``row`` holds for ``name`` (0: never bound)."""
        return self._bound.get(row, {}).get(name, 0)

    def step(self, x, positions, r2t, seq_lens, rpi, out_loc, slots: int, max_pos: int):
        """A draft step's six launches -> the final norm's rows, bf16 [S, 6144]
        (this width's own buffer). ``x``: the block's embeddings, bf16 [S, 6144],
        which no launch writes; the other tensors are SGLang's step tensors
        (``__call__``). The tables are bound (``bind``)."""
        b = self.bufs[x.shape[0]]
        self.entry(x, b["qkv"][0], positions, max_pos, self.tables[0])
        res = x
        for i in range(LAYERS):
            last = i == LAYERS - 1
            self(
                "final" if last else "front",
                b["qkv"][i % 2],
                res,
                b["res"][i % 2],
                b["out"] if last else b["qkv"][(i + 1) % 2],
                r2t,
                seq_lens,
                rpi,
                out_loc,
                positions,
                slots,
                max_pos,
                self.tables[1 + i],
            )
            res = b["res"][i % 2]
        return b["out"]

    def region(self, s: int, name: str) -> torch.Tensor:
        """A view of a scratch region of the width's last launch (the tests)."""
        off, nbytes = draft_layer.scratch_layout(s)[name]
        return self.scratch[s][off : off + nbytes]

    def close(self) -> None:
        for buf in (*self._scratch.values(), *self._entry_scratch.values()):
            buf.close()
        self.scratch = {}
