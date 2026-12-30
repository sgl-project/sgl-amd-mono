# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from karverma-amd/vllm's port (vllm/models/deepseek_v41/amd/mono/gfx1250/
# runner.py), itself from ROCm/ATOM (https://github.com/ROCm/ATOM) pull requests 4540 at
# e136fee24 and 4542 at c7217c23f, MIT License, Copyright (C) 2026, Advanced Micro
# Devices, Inc.: atom/models/deepseek_v41/mono/gfx1250/{runner,xnack}.py
"""The step kernel's runner on one TP rank: the builds, the bound tables, the peer
buffers, the launches of a step.

A step is ``step()`` (the preparation launch: the step's inputs from SGLang's tensors;
the target launch: Engram's lookup, 40 layers, head, sampling, verification) and
``verify_outputs()`` (the emitted tokens and the verdict, copied out behind the target
launch). The draft launch (draft context, 3 draft layers, draft head, Markov) is built
but not issued in check mode. Serving (``serving=True``) holds each step's draft launch
until ``launch_draft()`` (ROCm/ATOM #4542, karverma-amd/vllm patch 0007): the caller
issues it at the next step, once SGLang queued its copies of this step's outputs and the
next step's pages are mapped (the draft block writes its rows there), and reads the next
step's drafts with ``draft_ids()``; ``drop_draft()`` discards it when another path draws
the next drafts.

Construction is collective over the TP group: every rank reaches the same agreements in
the same order, so ``MonoUnsupported`` is raised on every rank or on none.

A wait that runs out in the kernel (a hand-off or a peer's message did not come) writes
the STOP word on every rank's receive buffer; it is read behind each target launch and
``StepTimeout`` raised at the next step: the outputs of a step computed on stale data
are not valid.

Every ``STATS_STEPS`` launches one log line gives the step period, the target launch's
GPU time and the tokens a step emitted, from what a target launch leaves anyway (its
stamps, the verdict in page-locked memory): no wait, no launch.
"""

from __future__ import annotations

import collections
import importlib
import logging
import os
import time

import numpy as np
import torch

from . import buffers, build_pool, overrides
from .config import ROWS_PER_REQ, TP, WIDTHS, admission_refusal
from .inputs import NGRAM, OUT_SLOT_ROW, SP_ROWS, SamplingRows, fill_step, step_refusal
from .kernels import dims as D
from .numa_opt_out import opt_out_of_numa_balancing
from .tables import StepTables, group_agree
from .weights import MonoUnsupported

logger = logging.getLogger(__name__)

NL, NDR = D.LAYERS, D.DRAFT_LAYERS
KERNELS = __package__ + ".kernels"
KERNEL_MODULES = (
    "device attention front moe draft_ctx head sample_common sample markov tail step prep lds_clear"
).split()
STATUS_SLOTS = (
    4  # page-locked STOP/stamp slots of the fused rounds (read two launches later)
)
# A layer-stamps build (the harness; ``overrides.LAYER_STAMPS``: a file prefix). Every CTA stamps up to twelve
# points of each layer and the launches' tails (``step.build(layer_stamps=True)``); every LAYER_STAMPS_EVERY steps the
# host waits for the device and appends that step's stamps to ``<prefix>.rank<r>.bin`` (``layer_stamp_record``).
# With LAYER_STAMPS_IDS a record also carries the target layers' routed expert ids; with
# LAYER_STAMPS_INDEX the build stamps 8 more points inside
# each indexer layer's index chain (the width plan's lstamp_idx). Both launches' code differs, and the sampled step loses its overlap: compare the totals with a default run.
LSTAMP_MAGIC2 = 0x32504D54534C  # "LSTMP2"
# The draft launch's drafts ("mids") sit MIDS_ROOM bytes into their buffer, so one request's step ids [bonus, drafts] can be
# an int32 view that ends in them (``step_ids_on_mids``): the draft launch then writes the next step's ids 1..5 itself.
MIDS_ROOM = 16  # bytes in front of the drafts that no kernel writes (keeps the drafts 16-byte aligned)
# (ROCm/ATOM #4542 / #4622 `_rot_vote`, karverma-amd/vllm patch 0007 `RotationVote`) the cluster rotation of the target
# and draft launches: the step is built with rotation, and each request picks its rotation from its first target
# launches' CTA start stamps
ROT_N = 4  # whole-cluster shifts 0..3 reach every split of the 8 cluster groups
ROT_VOTE = 5  # target launches a request votes with at most (3 alike decide early)


def layer_stamp_record(step, start, end, draft, stamps, ids=None) -> bytes:
    """One sampled step: int64 ``[LSTAMP_MAGIC2, step, target start, target end, draft
    start, draft end, rows, points, CTAs, id layers, id slots]`` (100 MHz ticks; the
    draft pair 0: not timed), then the int32 stamps ``[rows][points][CTAs]`` (the last
    row: the tails, ``step.LST_*``), then the int32 expert ids ``[id layers][id slots]``."""
    stamps = np.ascontiguousarray(stamps, dtype=np.int32)
    ids = (
        np.zeros((0, 0), dtype=np.int32)
        if ids is None
        else np.ascontiguousarray(ids, dtype=np.int32)
    )
    d0, d1 = draft or (0, 0)
    head = np.array(
        [LSTAMP_MAGIC2, step, start, end, d0, d1, *stamps.shape, *ids.shape],
        dtype=np.int64,
    )
    return head.tobytes() + stamps.tobytes() + ids.tobytes()


class NoFenceEvent:
    """A HIP event created with hipEventDisableTiming | hipEventDisableSystemFence."""

    def __init__(self) -> None:
        import ctypes

        self._c = ctypes
        self._hip = ctypes.CDLL("libamdhip64.so")
        self._ev = ctypes.c_void_p()
        rc = self._hip.hipEventCreateWithFlags(
            ctypes.byref(self._ev), ctypes.c_uint(0x2 | 0x20000000)
        )
        if rc != 0:
            raise RuntimeError(f"hipEventCreateWithFlags failed ({rc})")

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what} failed ({rc})")

    def record(self) -> None:
        stream = self._c.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self._hip.hipEventRecord(self._ev, stream), "hipEventRecord")

    def synchronize(self) -> None:
        self._check(self._hip.hipEventSynchronize(self._ev), "hipEventSynchronize")

    def wait(self, stream: torch.cuda.Stream) -> None:
        s = self._c.c_void_p(stream.cuda_stream)
        self._check(self._hip.hipStreamWaitEvent(s, self._ev, 0), "hipStreamWaitEvent")


STOP_WORDS = 16  # int32 words of a receive buffer's STOP area: [0] the STOP word, [4 + rank] the site + 1 it stopped at
IXR_BYTES = (
    (D.SERVE_MAX_ROWS + 24) * 512 * 8
)  # the index selections' exchange area past the STOP area (step.IXR_OFF)
LITE_BYTES = (
    4 * D.CTAS
)  # a rotating build's start stamps past the exchange area (step.LITE_OFF)
POLL_EXPIRY_OFF = (
    8 << 20
)  # bytes into the pinned ``outh``: the kernel's wait-expiry words (step.py tmo_ctx)
STEP_MS_LIMIT = 18000.0  # a wait that runs out costs its launch >= 20 s (POLL_TICKS)
EXPIRY_WORDS = 64  # the kernel's wait-expiry words at POLL_EXPIRY_OFF: one a site id below 64 (device.poll_fail)
STOP_GRACE_S = 60.0  # longer than a stuck peer's remaining bounded waits (~20 s each)
STATS_STEPS = 256  # launches a statistics line
STATS_PERIOD_MS = (
    100.0  # a longer start-to-start time is the wait for a request, not a step's period
)
NORETRY_PARAM = "/sys/module/amdgpu/parameters/noretry"
CODEGEN_ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"
PREP, TARGET, DRAFT = 0, 1, 2  # the step's launchers, in stream order


class StepTimeout(RuntimeError):
    """A wait of the step kernel ran out (a hand-off or a peer's tag did not arrive in
    time): the step's results were computed on stale data."""


def xnack_codegen(arch: str, noretry: int | None, environ) -> bool:
    """Selects FlyDSL's code generation for gfx1250 code objects with xnack "any" (LLVM
    reads ``CODEGEN_ENV`` at each build); returns whether it is the xnack-off one (no
    ``s_wait_xcnt`` after loads that overwrite their address registers). The kernel's
    memory is all resident, so no access is retried. Off only where the device does not
    report xnack+ and the amdgpu driver does not retry faults (``noretry`` readable and
    not 0)."""
    off = "xnack+" not in arch and noretry not in (None, 0)
    if off:
        environ[CODEGEN_ENV] = "0"
    else:
        environ.pop(CODEGEN_ENV, None)
    return off


def amdgpu_noretry() -> int | None:
    """The amdgpu module's ``noretry`` parameter, None where it cannot be read."""
    try:
        with open(NORETRY_PARAM) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def failure_report(
    expiry: list[int],
    stop: list[int],
    start: int,
    exits: np.ndarray,
    site_names: dict[int, str],
    wait0: int,
) -> str:
    """What a failed target launch left: the wait sites whose expiry word it wrote (site
    name: the launch epoch it wrote), the STOP area's nonzero words, and the CTAs that
    never stamped their exit or stamped it last (ms past CTA 0's entry)."""

    def name(i: int) -> str:
        if i in site_names:
            return site_names[i]
        return f"global wait {i - wait0}" if i >= wait0 else f"site {i}"

    expired = (
        ", ".join(f"{name(i)} (site {i}): {w:#x}" for i, w in enumerate(expiry) if w)
        or "none"
    )
    words = (
        ", ".join(f"[{i}] {w & 0xFFFFFFFF:#x}" for i, w in enumerate(stop) if w)
        or "none"
    )
    unstamped = np.flatnonzero(exits == 0)
    stamped = np.flatnonzero(exits != 0)
    last = ""
    if start and stamped.size:
        order = stamped[np.argsort(exits[stamped])[::-1][:6]]
        last = ", ".join(
            f"{int(c)}: {(int(exits[c]) - start) / 1e5:.1f}" for c in order
        )
    return (
        f"expired waits: {expired}; STOP area: {words}; CTAs without an exit stamp: "
        f"{unstamped.size} {unstamped[:16].tolist()}; last exits (CTA: ms): {last or 'none'}"
    )


def recv_bytes(stop_off: int, ixr_off: int) -> int:
    """Bytes of a rank's receive buffer: the two parity halves (the step epoch flips
    between them), the STOP area at ``stop_off``, the kernel's failure records and wait map
    past it, then the index selections' exchange area at ``ixr_off``; rounded to 2 MB."""
    assert ixr_off > stop_off
    return -(-(ixr_off + IXR_BYTES + LITE_BYTES) // (2 << 20)) * (2 << 20)


def rotation_class(stamps: np.ndarray) -> int | None:
    """The late window of a target launch's CTA start stamps (``[256]`` int32, the
    steady counter's low word, by hardware CTA index). The hardware queue dispatches
    the 16 clusters to two halves of the GPU; the 8 cluster groups (cluster % 8) show 4
    early and 4 late ones. Returns the late window's first group, 0..7 (None: a CTA
    left no stamp)."""
    a = stamps.astype(np.int64) & 0xFFFFFFFF
    if (a == 0).any():
        return None
    sk = ((a - a[0] + 2**31) & 0xFFFFFFFF) - 2**31  # start offsets, wrap-safe
    sk = sk - np.median(sk)
    g = sk.reshape(16, 16).mean(1).reshape(2, 8).mean(0)
    g = g - g.mean()
    win = np.array(
        [[1 if (k - s) % 8 < 4 else -1 for k in range(8)] for s in range(8)],
        dtype=np.float64,
    )
    return int(
        np.argmax(win @ g / (np.linalg.norm(win, axis=1) * np.linalg.norm(g) + 1e-12))
    )


class RotationVote:
    """A request's cluster rotation. Which clusters share a GPU half is drawn again each
    time the hardware queue starts after a drain, and the step's timing depends
    on the split (ATOM's note). The first ``ROT_VOTE`` target launches of a request vote with
    their classes (3 alike decide early); rotation ``(-class) % 4`` puts the late window
    on the groups {0..3} | {4..7}, the preferred split."""

    def __init__(self, rank: int) -> None:
        self.rank, self.rot, self.changes = rank, 0, 0
        self.request, self.history, self.left = None, [], ROT_VOTE

    def begin(self, request) -> None:
        """The step's requests: a new request votes again."""
        if request != self.request:
            self.request, self.history, self.left = request, [], ROT_VOTE

    def add(self, stamps: np.ndarray) -> None:
        """One target launch's start stamps."""
        c = rotation_class(stamps)
        if c is None or self.left <= 0:
            return
        h = self.history
        h.append(c % ROT_N)
        self.left -= 1
        p = max(range(ROT_N), key=h.count)
        if h.count(p) >= 3 or len(h) >= ROT_VOTE:
            self.left = 0
            d = (-p) % ROT_N
            self.changes += int(d != self.rot)
            logger.info(
                "gfx1250 step: cluster class %d, rotation %d -> %d (rank %d, %d changes so far)",
                p,
                self.rot,
                d,
                self.rank,
                self.changes,
            )
            self.rot = d


def expiry_bytes(params: dict) -> int:
    """Bytes the kernel may write past ``POLL_EXPIRY_OFF`` of the pinned ``outh`` when a
    wait runs out, for the width plan's process parameters."""
    if params["barstamp"]:
        return 65536 + 40 * 256 * 32 + 256 * 16 * 4 * 4
    if params["awsplit"]:
        return 65536 + 40 * 256 * 32
    return 16896


def llvm_knobs_text(params: dict) -> str:
    """The build log's note of the width plan's LLVM compile options (empty when all are off)."""
    on = [
        text
        for name, text in (
            ("draft_noah", "draft"),
            ("target_noah", "target"),
        )
        if params[name]
    ]
    return f", LLVM anti-hints off for the {' and '.join(on)}" if on else ""


def step_ms(start: int, exits: np.ndarray) -> float:
    """GPU milliseconds of a target launch from its stamps (the 100 MHz steady counter;
    0: not stamped): CTA 0's entry to the last CTA's exit."""
    stamped = exits[exits != 0]
    if not start or not stamped.size:
        return 0.0
    return max(int(stamped.max()) - int(start), 0) / 1e5


class StepStats:
    """The launches' figures over ``every`` launches: the period (a target launch's start
    to the next one's, the waits between requests left out), the target launch's GPU
    time and the tokens a step emitted."""

    def __init__(self, every: int = STATS_STEPS) -> None:
        self.every = every
        self.last = 0
        self.periods: list[float] = []
        self.targets: list[float] = []
        self.tokens = self.steps = 0

    def add(self, start: int, target_ms: float, tokens: int) -> str | None:
        """One target launch: its start stamp (100 MHz ticks), GPU milliseconds and
        emitted tokens. Returns the line to log when ``every`` launches are in, else
        None."""
        if self.last and 0 < start - self.last < STATS_PERIOD_MS * 1e5:
            self.periods.append((start - self.last) / 1e5)
        self.last = start
        self.targets.append(target_ms)
        self.tokens += tokens
        self.steps += 1
        if self.steps < self.every:
            return None
        period = float(np.median(self.periods)) if self.periods else 0.0
        per_step = self.tokens / self.steps
        line = (
            f"{self.steps} launches: period {period:.3f} ms, target launch "
            f"{float(np.median(self.targets)):.3f} ms, {per_step:.2f} tokens a step"
        )
        self.periods, self.targets, self.tokens, self.steps = [], [], 0, 0
        return line


class StepRunner:
    """Args:
    ck: this rank's checkpoint copies (``weights.Checkpoint``).
    model: SGLang's ``DeepseekV4ForCausalLM``.
    text_config: the checkpoint's text config.
    rank, cpu_group: this rank in the TP group and the group's CPU (gloo) group.
    noise_token_id: the DSpark noise token.
    forced: synthetic acceptance ``(nf, fr)`` of the verify stage, or None (real
        verification).
    serving: the kernel serves the steps (a draft launch held after each target
        launch), not check mode.
    """

    def __init__(
        self,
        ck,
        model,
        text_config,
        rank: int,
        cpu_group,
        noise_token_id,
        forced=None,
        serving: bool = False,
    ) -> None:
        from sgl_amd_mono.common.peer import PeerBuffer, PeerMemoryError

        self.rank, self.cpu_group = rank, cpu_group
        self.serving = serving
        self._draft_pending: tuple | None = (
            None  # the last step's draft launch arguments
        )
        opt_out_of_numa_balancing()  # this worker owns the step's page-locked buffers
        self.device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(self.device)
        off = xnack_codegen(props.gcnArchName, amdgpu_noretry(), os.environ)
        logger.info(
            "gfx1250 step: xnack-%s code generation (%s)",
            "off" if off else "default",
            props.gcnArchName,
        )
        try:
            self.K = {
                n: importlib.import_module(f"{KERNELS}.{n}") for n in KERNEL_MODULES
            }
        except (
            Exception
        ) as err:  # a kernel source this FlyDSL cannot import: identical on every rank
            raise MonoUnsupported(
                f"step kernel import: {type(err).__name__}: {err}"
            ) from err
        M, SP, WP = self.K["step"], self.K["sample"], self.K["attention"].WP
        miss = buffers.check_catalog(self.K)
        if miss:
            raise MonoUnsupported(f"pointer catalog out of date: {miss[:4]}")
        if (SP.OUT_SLOT_ROW, SP.SP_ROWS) != (
            OUT_SLOT_ROW,
            SP_ROWS,
        ) or SP.COM_NEXIT < D.CTAS:
            raise MonoUnsupported(
                "sampling layout: the output slot's row, the sampling rows or the exit stamps"
            )
        if M.ES.NGR != NGRAM:
            raise MonoUnsupported(f"Engram n-grams of {M.ES.NGR} tokens")
        self.softmax_scale = float(model.model.layers[0].self_attn.softmax_scale)
        self.scratch = {
            n: torch.zeros(b, dtype=torch.uint8, device=self.device)
            for n, b in buffers.scratch_bytes(self.K, NL + NDR).items()
        }
        prefix = overrides.LAYER_STAMPS
        if prefix:  # (layer-stamps build) tcom grows by the draft launch's start and exit stamps (step.COM_DT0)
            self.scratch["tcom"] = torch.zeros(
                max(self.scratch["tcom"].numel(), (M.COM_DT0 + 1 + D.CTAS) * 8),
                dtype=torch.uint8,
                device=self.device,
            )
        # the verify also writes its outputs to pinned host memory, and a wait that runs out its expiry words past
        # POLL_EXPIRY_OFF of it
        self.scratch["outh"] = torch.zeros(
            max(
                self.scratch["outh"].numel(),
                POLL_EXPIRY_OFF + expiry_bytes(WP.params_from()),
            ),
            dtype=torch.uint8,
            pin_memory=True,
        )
        # the drafts' own bytes, behind MIDS_ROOM bytes that no kernel writes
        self._mids_room = torch.zeros(
            MIDS_ROOM + self.scratch["mids"].numel(),
            dtype=torch.uint8,
            device=self.device,
        )
        self.scratch["mids"] = self._mids_room[MIDS_ROOM:]
        if (M.IXR_BYTES, M.LITE_OFF, M.LITE_BYTES) != (
            IXR_BYTES,
            M.IXR_OFF + IXR_BYTES,
            LITE_BYTES,
        ):
            raise MonoUnsupported(
                "receive buffer: the exchange area or the start stamps moved"
            )
        nbytes = recv_bytes(M.STOP_OFF, M.IXR_OFF)
        self._layer_stamps = bool(prefix)
        self._lstamp_file = None
        if (
            prefix
        ):  # (layer-stamps build) the layer stamps and expert ids past the start stamps
            nbytes = max(nbytes, -(-M.LSTAMP_END // (2 << 20)) * (2 << 20))
        # fine-grained: the step's few-word peer pushes (Markov, sampling) waited long for an uncached store
        try:
            self.peer = PeerBuffer(
                nbytes, cpu_group, rank, TP, self.device, fine_grained=True
            )
        except PeerMemoryError as err:
            raise MonoUnsupported(str(err)) from err
        self.recv = [int(a) for a in self.peer.addresses.tolist()]
        if prefix:
            self._lstamp = self.peer.bytes[
                M.LSTAMP_OFF : M.LSTAMP_OFF + M.LSTAMP_BYTES
            ].view(torch.int32)
            self._lstamp_ids = self.peer.bytes[M.LSTAMP_IDS_OFF : M.LSTAMP_END].view(
                torch.int32
            )
            self._lstamp_file = open(f"{prefix}.rank{rank}.bin", "ab")  # noqa: SIM115 - closed in close()
        # past the halves: the STOP area, the failure records, the wait map and the selections' exchange area, zeroed
        # once (the construction's collectives order it before any peer's write; a stop is final)
        self.peer.bytes[M.STOP_OFF :].zero_()
        torch.cuda.synchronize()
        if cpu_group is not None:
            torch.distributed.barrier(group=cpu_group)
        self._stop = self.peer.bytes[M.STOP_OFF : M.STOP_OFF + STOP_WORDS * 4].view(
            torch.int32
        )
        self._stop_host = torch.zeros(STOP_WORDS, dtype=torch.int32, pin_memory=True)
        # the cluster rotation (``RotationVote``): the launches' ``rot`` argument. While a
        # request votes, each target launch's start stamps (the kernel writes them at
        # LITE_OFF of this rank's receive buffer) are copied behind it
        self._vote = RotationVote(rank)
        self._lite = self.peer.bytes[M.LITE_OFF : M.LITE_OFF + LITE_BYTES].view(
            torch.int32
        )
        self._lite_host = torch.zeros(D.CTAS, dtype=torch.int32, pin_memory=True)
        self._lite_owed = None  # the request whose stamps are in the copy, if any
        # the target launch's stamps: CTA 0's entry, then each CTA's exit
        self._stamps = (SP.COM_T0, SP.COM_EXIT, SP.COM_EXIT + D.CTAS)
        self._stamps_host = torch.zeros(
            self._stamps[2] - self._stamps[0], dtype=torch.int64, pin_memory=True
        )
        self._stop_ready = torch.cuda.Event()
        self._stop_ready.record()
        self._owed = False
        # fused rounds: the round's epilogue launch writes the STOP area and the stamps
        # into these page-locked slots (launch k: slot k % STATUS_SLOTS), and the host
        # reads launch k's at launch k + 2, once its wait on launch k + 1's target launch
        # (behind launch k's epilogue in stream order) returned: no copy, no event
        self._stop_slots = torch.zeros(
            STATUS_SLOTS, STOP_WORDS, dtype=torch.int32, pin_memory=True
        )
        self._stamp_slots = torch.zeros(
            STATUS_SLOTS, self._stamps_host.numel(), dtype=torch.int64, pin_memory=True
        )
        self._status_owed: collections.deque[int] = collections.deque()
        self._stats = StepStats()
        self.last_ms = (
            0.0  # the GPU time of the last checked target launch, by its stamps
        )
        # the verify's accepted drafts of the last step, in the page-locked copy of its outputs (slot 0's verdict)
        self._accepted = self.scratch["outh"][
            2 * SP.OUT_SLOT_BYTES : 2 * SP.OUT_SLOT_BYTES + 4 * D.MAX_REQ
        ].view(torch.int32)
        self._accepted_np = self._accepted.numpy()
        self._emitted_last = (
            1  # the last step's tokens, read once its target launch is done
        )
        self.tables = StepTables(
            self.K,
            ck,
            model,
            text_config,
            self.scratch,
            self.recv,
            rank,
            noise_token_id,
            cpu_group=cpu_group,
        )
        self.draft_rope = self.tables.draft_rope
        self.sampling = SamplingRows(forced)
        # the preparation launch's pointers (``kernels/prep.py`` keys), refilled when an address changes
        self._prep_keys = self.K["prep"].keys(len(self.tables.state_layers))
        self._ptab = torch.zeros(
            len(self._prep_keys), dtype=torch.int64, device=self.device
        )
        self._prep_bound = None
        # by the step's rows: (key, {rotation: the step's CUDA graph}), and the last eager step's key
        self._graph: dict[int, tuple] = {}
        self._seen: dict[int, tuple] = {}
        # the step event without the system-scope fence (no L2 writeback and invalidate in the
        # window): the host reads page-locked outputs only after SGLang's copy_done, which has it
        self._ev_target = NoFenceEvent()
        self.verify_ready = torch.cuda.Event()
        self.output_stream = torch.cuda.Stream()
        self._steps = 0
        self._rows = ROWS_PER_REQ  # the last step's rows
        t0 = time.perf_counter()
        # the rows a step may have: a target and a draft launch each
        self.widths = WIDTHS
        self.max_requests = self.widths[-1] // ROWS_PER_REQ
        self._fast: list = []  # the launchers' compiled functions (``_build``)
        self.launchers = self._build()
        self.scratch_mb = sum(t.numel() for t in self.scratch.values()) / 2**20
        self.recv_mb = nbytes / 2**20
        logger.info(
            "gfx1250 step: built %s rows in %.1f s, %.1f MB scratch, %.1f MB receive, pages of %d tokens, %d serve rows%s%s (rank %d)",
            self.widths,
            time.perf_counter() - t0,
            self.scratch_mb,
            self.recv_mb,
            1 << D.WBLK_SH,
            D.SERVE_MAX_ROWS,
            "" if forced is None else f", forced acceptance {forced}",
            llvm_knobs_text(self.K["attention"].WP.params_from()),
            self.rank,
        )

    # ------------------------------------------------------------ builds
    def _build(self) -> tuple:
        """The preparation, target and draft launchers, compiled (JIT or disk cache) before
        the first launch and admitted on this device; then every rank waits for the
        others. The kernel's cross-rank polls give up after 2 s: ranks compiling seconds
        apart would time out the first launch."""
        import flydsl.compiler as flyc

        from .code_objects import launcher_code_objects
        from .device_query import blocks_per_cu, code_object_target, entry_symbol

        M = self.K["step"]
        jobs = [
            (
                (rows, self.rank),
                dict(
                    NL=NL,
                    ndr=NDR,
                    trd=rows // ROWS_PER_REQ * D.DSPARK_W,
                    part=part,
                    sources=M.SOURCES,
                    kv_rec="fp8",
                    index_fp4=True,
                    rotate=True,
                    layer_stamps=self._layer_stamps,
                ),
            )
            for rows in self.widths
            for part in (
                "target",
                "draft",
            )  # launchers TARGET, DRAFT, then the next width's
        ]
        built = [M.build(*args, **kwargs) for args, kwargs in jobs]
        look, S = self.tables.lookup, self.scratch
        prep = self.K["prep"].build(
            ROWS_PER_REQ,
            ROWS_PER_REQ - 1,
            buffers.T_MAX,
            len(self.tables.state_layers),
            NGRAM,
            look["depth"],
            look["pad_id"],
            look["dead_token"],
            S["cnt"].numel() // 4,
            S["ss"].numel() // 4,
            S["mbest"].numel() // 8,
            self.sampling.pinned.numel(),
        )
        launchers = (prep, *(b[0] for b in built))
        why = None
        try:
            # compiled, not launched. The compiled functions are kept (``_launch``): a
            # first call would trace its launcher again, seconds of a served round
            stream = torch.cuda.current_stream()
            args = (*self._launch_args(), stream)
            self._fast = [
                flyc.compile(
                    prep,
                    *(self._ptab.data_ptr(), ROWS_PER_REQ, 1, stream),
                    compile_only=True,
                )
            ]
            made = build_pool.build_all(jobs, [i["KEY"] for _, i in built], TP)
            self._fast += [
                build_pool.adopt(launch, args, *m)
                if m
                else flyc.compile(launch, *args, compile_only=True)
                for (launch, _), m in zip(built, made)
            ]
            props = torch.cuda.get_device_properties(self.device)
            binaries = [
                (elf, entry_symbol(elf), D.CTAS, info["BLOCK"], info["SMEM"], D.CL)
                for launch, (_, info) in zip(launchers[1:], built)
                for elf in launcher_code_objects(launch)
            ]
            why = admission_refusal(
                binaries,
                props.gcnArchName,
                props.warp_size,
                props.multi_processor_count,
                blocks_per_cu,
                code_object_target,
            )
            if why is None:
                why = self._clear_lds()
        except Exception as err:  # a compile that fails on this rank alone must still reach the agreement
            why = f"step kernel build: {type(err).__name__}: {err}"
        if not group_agree(why is None, self.cpu_group):
            raise MonoUnsupported(
                why or "another TP rank's device cannot run the step kernel"
            )
        if self.cpu_group is not None:
            torch.distributed.barrier(group=self.cpu_group)
        return launchers

    def _clear_lds(self) -> str | None:
        """Zeroes every CU's LDS (``kernels/lds_clear.py``): a process that died in its first
        launch leaves the tags this process's first launch waits for, and that launch never
        ends. Returns why the device cannot run the step (its CTAs were not all resident at
        once), or None."""
        words = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.K["lds_clear"].build()(words.data_ptr(), torch.cuda.current_stream())
        came, saw = words.tolist()
        if saw == D.CTAS:
            return None
        return f"{came} CTAs ran, {saw} of the step's {D.CTAS} were resident at once"

    def _launch_args(self) -> tuple:
        """A launch's arguments: the first four ranks' receive buffers, the hand-off
        counters, the softmax scale, the pointer tables, the target layer range (every
        layer) and the cluster rotation."""
        t = self.tables
        return (
            *self.recv[:4],
            self.scratch["cnt"].data_ptr(),
            self.softmax_scale,
            t.fptab.data_ptr(),
            t.tp.data_ptr(),
            0,
            NL,
            self._vote.rot,
        )

    def _launcher(self, part: int, rows: int) -> int:
        """The launcher index of a step of ``rows`` rows: ``TARGET`` or ``DRAFT`` of its width."""
        return part + 2 * self.widths.index(rows)

    def _launch(self, i: int, args: tuple) -> None:
        """Launcher ``i``, through the compiled function ``_build`` kept: no trace,
        signature binding or cache key a call (host time on every call)."""
        self._fast[i](*args)

    # ------------------------------------------------------------ a step
    def _report_failure(self, stop: list[int]) -> None:
        """Logs what the failed launch left on this rank, after ``STOP_GRACE_S``: a rank
        still in its stuck launch ends it (its waits are bounded) and reports its own sites
        before this rank's exit unmaps the buffers it polls."""
        time.sleep(STOP_GRACE_S)
        hx = self.K["device"]
        expiry = (
            self.scratch["outh"][POLL_EXPIRY_OFF : POLL_EXPIRY_OFF + 4 * EXPIRY_WORDS]
            .view(torch.int32)
            .tolist()
        )
        t0, e0, _ = self._stamps
        stamps = self._stamps_host.numpy()
        report = failure_report(
            expiry,
            stop,
            int(stamps[0]),
            stamps[e0 - t0 :],
            hx._SITE_NAMES,
            hx.SITE_WAIT0,
        )
        positions = self._last_positions
        logger.error(
            "gfx1250 step: rank %d, launch %d failed: %s; the next step's positions %s",
            self.rank,
            self._steps,
            report,
            positions.tolist(),
        )

    def check_previous(self) -> float:
        """Raises ``StepTimeout`` when the previous target launch ran out a wait: its STOP
        area and stamps were copied behind it. Returns that launch's GPU milliseconds by
        its stamps (0.0: none owed). Fused rounds: the launch before the previous one,
        whose epilogue wrote them (``status_slot``)."""
        if self._status_owed:
            done = (
                self._steps - 2
            )  # its epilogue ran before the target launch waited on
            if self._status_owed[0] > done:
                return 0.0
            k = self._status_owed.popleft()
            slot = k % STATUS_SLOTS
            self._stop_host.numpy()[:] = self._stop_slots[slot].numpy()
            self._stamps_host.numpy()[:] = self._stamp_slots[slot].numpy()
            self._owed = True
        else:
            self._stop_ready.synchronize()
        words = self._stop_host.tolist()
        if words[0]:
            sites = {r: w - 1 for r, w in enumerate(words[4 : 4 + TP]) if w}
            self._report_failure(words)
            raise StepTimeout(
                f"gfx1250 step: a device wait ran out (STOP {words[0] & 0x7FFFFFFF:#x}, rank {self.rank}, "
                f"stopped sites by rank {sites}); the step's outputs are invalid"
            )
        if not self._owed:
            return 0.0
        self._owed = False
        t0, e0, e1 = self._stamps
        stamps = self._stamps_host.numpy()
        ms = step_ms(int(stamps[0]), stamps[e0 - t0 : e1 - t0])
        if ms > STEP_MS_LIMIT:
            self._report_failure(self._stop_host.tolist())
            raise StepTimeout(
                f"gfx1250 step: a step took {ms:.0f} ms on the GPU (a device wait ran out, rank {self.rank}); "
                "its outputs are invalid"
            )
        self.last_ms = ms
        line = self._stats.add(int(stamps[0]), ms, self._emitted_last)
        if line is not None and self.rank == 0:
            logger.info("gfx1250 step: %s", line)
        return ms

    def _bind_prep(
        self, input_ids, positions, table_rows, state_tables, lookback
    ) -> tuple:
        """Points the preparation launch at this step's tensors; returns their addresses and
        strides (the key of the step's CUDA graph: a replay reads the same addresses)."""
        if (
            input_ids.dtype != torch.int32
            or positions.dtype != torch.int64
            or table_rows.dtype != torch.int32
            or lookback.dtype != torch.int32
            or lookback.ndim != 2
            or lookback.stride(1) != 1
            or lookback.shape[1] != self.tables.lookup["depth"]
            or not (
                input_ids.is_contiguous()
                and positions.is_contiguous()
                and table_rows.is_contiguous()
            )
        ):
            raise MonoUnsupported(
                f"step inputs: ids {input_ids.dtype}, positions {positions.dtype}, rows {table_rows.dtype}, "
                f"lookback {tuple(lookback.shape)} {lookback.dtype}"
            )
        rings = {}
        for n, (layer, table) in enumerate(state_tables.items()):
            if table.dtype != torch.int32 or table.ndim != 2:
                raise MonoUnsupported(
                    f"layer {layer} state table {tuple(table.shape)} {table.dtype}"
                )
            rings.update({f"ring{n}": table.data_ptr(), f"rstr{n}": table.stride(0)})
        key = (
            input_ids.data_ptr(),
            positions.data_ptr(),
            table_rows.data_ptr(),
            lookback.data_ptr(),
            lookback.stride(0),
            tuple(sorted(rings.items())),
        )
        if key == self._prep_bound:
            return key
        if list(state_tables) != list(self.tables.state_layers):
            raise MonoUnsupported(f"state tables of layers {list(state_tables)}")
        S, C = self.tables.step, self.scratch
        at = {
            "pos": positions,
            "ids": input_ids,
            "breq": table_rows,
            "rpos": S["rpos"],
            "tids": S["tids"],
            "dids": S["dids"],
            "kmeta": S["kmeta"],
            "ibat": S["ibat"],
            "vis1": S["ibound1"],
            "vis2": S["ibound2"],
            "cp1": S["cplan1"],
            "wp1": S["wplan1"],
            "cp2": S["cplan2"],
            "wp2": S["wplan2"],
            "rope": self.draft_rope,
            "ctxcos": S["ctx_rcos"],
            "ctxsin": S["ctx_rsin"],
            "spsrc": self.sampling.pinned,
            "spdst": S["sparam"],
            "cnt": C["cnt"],
            "ss": C["ss"],
            "mbest": C["mbest"],
            "tmap": self.tables.lookup["token_map"],
            "look": lookback,
            "snap": S["snap"],
            **{f"slots{n}": S[f"slots{layer}"] for n, layer in enumerate(state_tables)},
        }
        values = {"lstr": lookback.stride(0), **rings}
        words = [
            values[k] if k in values else at[k].data_ptr() for k in self._prep_keys
        ]
        self._ptab.copy_(torch.tensor(words, dtype=torch.int64))
        self._prep_bound = key
        return key

    def _prepare(self, rows: int) -> None:
        """The preparation launch of a step of ``rows`` rows, on the current stream."""
        self._launch(
            PREP,
            (
                self._ptab.data_ptr(),
                rows,
                rows // ROWS_PER_REQ,
                torch.cuda.current_stream(),
            ),
        )

    def check_inputs(
        self, input_ids, positions, table_rows, state_tables, lookback
    ) -> list[str]:
        """Check mode: the step buffers the preparation launch wrote against their
        definition (``inputs.fill_step``, which leaves the buffers filled). Returns the
        names of those that differ."""
        self._bind_prep(input_ids, positions, table_rows, state_tables, lookback)
        S, look = self.tables.step, self.tables.lookup
        names = [
            k
            for k in S
            if k
            not in (
                "kvw",
                "kvw_d",
                "dgeom",
                "ctx_geom",
                "kmeta_d",
                "rpos_d",
                "ksel",
                "ksel_d",
                "knsel",
                "knsel_d",
            )
        ]
        held = {
            "cnt": self.scratch["cnt"],
            "ss": self.scratch["ss"],
            "mbest": self.scratch["mbest"],
        }
        self._prepare(input_ids.numel())
        torch.cuda.synchronize()
        got = {k: S[k].clone() for k in names} | {k: v.clone() for k, v in held.items()}
        fill_step(
            S,
            self.scratch,
            positions,
            input_ids,
            table_rows,
            state_tables,
            self.draft_rope,
            lookback,
            look["token_map"],
            look["pad_id"],
            look["dead_token"],
        )
        S["sparam"].copy_(self.sampling.pinned)
        want = {k: S[k] for k in names} | held
        return [
            k
            for k in got
            if not torch.equal(got[k].view(torch.uint8), want[k].view(torch.uint8))
        ]

    def step(
        self,
        input_ids,
        positions,
        table_rows,
        pages,
        state_tables,
        lookback,
        req_ids,
        temperatures,
        top_ps,
        seeds=None,
        end: int | None = None,
        kernel_drafts: bool = False,
    ) -> None:
        """One step's preparation and target launches, on the current stream.

        Args:
            input_ids, positions, table_rows: ``[rows]``, as ``inputs.fill_step``.
            pages: the requests' ``inputs.StepPages`` (a row a request, in batch order).
            state_tables: ratio-2 kv source layer -> ``[requests, 1]`` its ring.
            lookback: ``[requests, depth]`` the tokens before each request's first row.
            req_ids, temperatures, top_ps, seeds: the requests' sampling
                (``SamplingRows.fill``).
            end: a host bound on the furthest position + 1 (None: read from
                ``positions``, a device sync).
            kernel_drafts: the step verifies the drafts of this runner's last draft
                launch (its q is kept), not drafts another path drew.

        The preparation and target launches read fixed addresses only: the second step
        with the same addresses captures them as a CUDA graph, replayed from then on.
        """
        rows = input_ids.numel()
        if rows != len(req_ids) * ROWS_PER_REQ or rows not in self.widths:
            raise MonoUnsupported(f"{rows} rows for {len(req_ids)} requests")
        if end is None:
            end = int(positions.max()) + 1
        why = step_refusal(rows, end, pages.full.shape[1])
        if why is not None:
            raise MonoUnsupported(why)
        if not kernel_drafts:
            self.drop_draft()  # check mode, or drafts another path drew: no kernel q
        self.launch_draft()  # a held draft launch: before this step's preparation, in stream order
        self._last_positions = positions
        # All host work comes before the wait. After the previous target launch the GPU
        # still runs the round's small kernels and the draft launch, and
        # the host must issue this step's launch within that time.
        words = self.sampling.words(req_ids, temperatures, top_ps, seeds)
        self.tables.bind_step(pages.window, pages.full)
        key = (
            self._bind_prep(input_ids, positions, table_rows, state_tables, lookback),
            self.tables._tables_key,
        )
        # the previous preparation launch read the pinned sampling rows before its target
        # launch ran
        self._ev_target.synchronize()
        n = self._rows // ROWS_PER_REQ  # the previous step's requests
        self._emitted_last = int(self._accepted_np[:n].sum()) + n
        self._rows = rows
        self.sampling.stage(words)
        vote = self._vote
        vote.begin(tuple(req_ids))
        # the previous target launch's start stamps, copied behind it (done: the wait above)
        if self._lite_owed is not None and self._lite_owed == vote.request:
            vote.add(self._lite_host.numpy())
        self._lite_owed = None

        target = self._launcher(TARGET, rows)

        def first() -> None:
            self._prepare(rows)
            self._launch(target, (*self._launch_args(), torch.cuda.current_stream()))

        graph = self._graph.get(rows)
        if graph is not None and graph[0] == key:
            graph[1][vote.rot].replay()
        elif self._seen.get(rows) == key:
            # the same addresses as the previous eager step: capture, then replay. A key change
            # (another page table or state ring) captures again. Voting: one graph a rotation
            # (the launch's rot argument is baked into it), all of them now, so a later vote
            # replays a graph that exists.
            graphs, cur = {}, vote.rot
            for rot in range(ROT_N):
                vote.rot = rot
                graphs[rot] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[rot], capture_error_mode="thread_local"):
                    first()
            vote.rot = cur
            self._graph[rows] = (key, graphs)
            logger.info(
                "gfx1250 step: captured the step graph of %d rows, %d rotations (rank %d)",
                rows,
                len(graphs),
                self.rank,
            )
            graphs[cur].replay()
        else:
            self._seen[rows] = key
            first()
        if vote.left > 0:
            # only while the request votes: 1 KB, before the event the next step waits on
            self._lite_host.copy_(self._lite, non_blocking=True)
            self._lite_owed = vote.request
        self._ev_target.record()
        if self.serving:
            self._draft_pending = (
                self._launcher(DRAFT, rows),
                (*self._launch_args(), torch.cuda.current_stream()),
            )
        # the previous launch's STOP area: after this launch was issued, so the wait is
        # off the GPU's path (a STOP is final, and this launch's outputs are checked at
        # the next step)
        self.check_previous()
        self._steps += 1
        if self._layer_stamps and self._steps % overrides.LAYER_STAMPS_EVERY == 0:
            self._dump_layer_stamps()

    def _dump_layer_stamps(self) -> None:
        """(layer-stamps build) waits for the device, then appends the target launch just
        issued (its layers' and tail's stamps, start and last exit, the expert ids) and
        the draft launch before it (its layers' stamps, its start and last exit) to the
        rank's file."""
        torch.cuda.synchronize()
        M = self.K["step"]
        t0, e0, e1 = self._stamps
        tcom = self.scratch["tcom"].view(torch.int64)
        tg = tcom[t0:e1].cpu().numpy()
        dr = tcom[M.COM_DT0 : M.COM_DT0 + 1 + D.CTAS].cpu().numpy()
        stamps = (
            self._lstamp.cpu().numpy().reshape(M.LSTAMP_ROWS, M.LSTAMP_PARTS, D.CTAS)
        )
        ids = (
            self._lstamp_ids.cpu().numpy().reshape(D.LAYERS, M.LSTAMP_IDW)
            if overrides.LAYER_STAMPS_IDS
            else None
        )
        self._lstamp_file.write(
            layer_stamp_record(
                self._steps,
                int(tg[0]),
                int(tg[e0 - t0 :].max()),
                (int(dr[0]), int(dr[1:].max())),
                stamps,
                ids,
            )
        )
        self._lstamp_file.flush()

    def launch_draft(self) -> None:
        """The last step's held draft launch, on the stream of its step (serving). It
        reads that step's verdict, positions and taps, and writes its block rows' draft
        KV at the positions past the step's accepted tokens: the caller maps their pages
        (the next step's rows) first."""
        pending, self._draft_pending = self._draft_pending, None
        if pending is None:
            return
        self._launch(*pending)
        self.sampling.launched()

    def prime_draft(
        self,
        input_ids,
        positions,
        table_rows,
        pages,
        state_tables,
        lookback,
        req_ids,
        temperatures,
        top_ps,
        bonus,
        seeds=None,
    ) -> None:
        """The draft launch of a request's first round after SGLang's prefill: a
        preparation launch whose row 0 is the anchor (the last position with KV), then
        the draft launch as if a target launch had accepted no draft at that row and
        sampled ``bonus``. The anchor's draft context KV is the prefill's, in SGLang's
        draft pool. It binds the same tensors as the round's ``step`` (one prep binding);
        the caller maps the block rows' pages first, and the step passes
        ``kernel_drafts=True``."""
        rows = input_ids.numel()
        if rows != len(req_ids) * ROWS_PER_REQ or rows not in self.widths:
            raise MonoUnsupported(f"{rows} rows for {len(req_ids)} requests")
        self.drop_draft()
        words = self.sampling.words(req_ids, temperatures, top_ps, seeds)
        self.tables.bind_step(pages.window, pages.full)
        self._bind_prep(input_ids, positions, table_rows, state_tables, lookback)
        self._ev_target.synchronize()  # the last preparation launch read the pinned rows
        self.sampling.stage(words)
        self._prepare(rows)
        # what a target launch leaves for its draft launch: accepted drafts, the bonus
        n = len(req_ids)
        self.scratch["verdict"].view(torch.int32)[:n].zero_()
        self.scratch["anc"].view(torch.int32)[:n].copy_(bonus.view(-1)[:n])
        self._launch(
            self._launcher(DRAFT, rows),
            (*self._launch_args(), torch.cuda.current_stream()),
        )
        self.sampling.launched()

    def drop_draft(self) -> None:
        """Another path draws the next drafts: the held draft launch is not issued, and
        no request keeps a kernel q."""
        self._draft_pending = None
        self.sampling.forget()

    @property
    def draft_held(self) -> bool:
        return self._draft_pending is not None

    def draft_ids(self, requests: int) -> torch.Tensor:
        """The next step's drafts ``[requests, 5]`` int32 (the draft launch's Markov
        block sampling), a view of the scratch the next draft launch rewrites."""
        ids = self.scratch["mids"].view(torch.int32)[: D.MAX_REQ * D.DSPARK_W]
        return ids.view(D.MAX_REQ, D.DSPARK_W)[:requests]

    def step_ids_on_mids(self) -> torch.Tensor:
        """One request's step ids ``[1 + 5]`` int32 whose last 5 are request 0's drafts
        in the scratch (``draft_ids(1)``): the bonus word, then the words the draft
        launch writes."""
        k = MIDS_ROOM - 4
        return self._mids_room[k : k + 4 * (1 + D.DSPARK_W)].view(torch.int32)

    def verify_outputs(self, requests: int, copy: bool = True):
        """``(tokens [requests, 6] int32, -1 past the emitted ones; verdict [3, requests]
        int32: accepted drafts, rejected drafts, anchor row)`` of the last target launch,
        copied out of the scratch the next launch rewrites, on a side stream right behind
        the target launch. ``copy=False``: views of that scratch instead, which only the
        current stream may read, and only before the next draft or target launch."""
        out = (
            self.scratch["outtok"]
            .view(torch.int32)[: D.MAX_REQ * ROWS_PER_REQ]
            .view(D.MAX_REQ, ROWS_PER_REQ)[:requests]
        )
        verdict = (
            self.scratch["verdict"]
            .view(torch.int32)[: 3 * D.MAX_REQ]
            .view(3, D.MAX_REQ)[:, :requests]
        )
        cur = torch.cuda.current_stream()
        if not copy:
            # the caller's epilogue launch writes the STOP area and the stamps
            # (``status_slot``). A copy on another stream would run while the next draft
            # launch is dispatched (it follows the target closely then): every
            # workgroup of a step launch must be resident at once, and one that could
            # not be placed hung a launch.
            self._status_owed.append(self._steps - 1)
            return out, verdict
        with torch.cuda.stream(self.output_stream):
            self._ev_target.wait(self.output_stream)
            out, verdict = out.clone(), verdict.clone()
            self.verify_ready.record()
            # the launch's STOP area and stamps, read at the next step (``check_previous``)
            self._stop_host.copy_(self._stop, non_blocking=True)
            t0, _, e1 = self._stamps
            self._stamps_host.copy_(
                self.scratch["tcom"].view(torch.int64)[t0:e1], non_blocking=True
            )
            self._stop_ready.record()
            self._owed = True
        out.record_stream(cur)
        verdict.record_stream(cur)
        cur.wait_event(self.verify_ready)
        return out, verdict

    def status_slot(self):
        """``(STOP area int32, stamps int64, their page-locked slots)`` of the last target
        launch, for the epilogue of a ``verify_outputs(copy=False)`` round."""
        slot = (self._steps - 1) % STATUS_SLOTS
        t0, _, e1 = self._stamps
        return (
            self._stop,
            self.scratch["tcom"].view(torch.int64)[t0:e1],
            self._stop_slots[slot],
            self._stamp_slots[slot],
        )

    def hidden(self, rows: int) -> torch.Tensor:
        """The target's final hidden states ``[rows, hidden]`` bf16 of the last target
        launch (after the final norm), a view."""
        return (
            self.scratch["xh"][: rows * D.HID * 2]
            .view(torch.bfloat16)
            .view(rows, D.HID)
        )

    def close(self) -> None:
        """Frees the peer buffers; only once no rank's kernel can touch them."""
        self.peer.close()
        if self._lstamp_file is not None:
            self._lstamp_file.close()
