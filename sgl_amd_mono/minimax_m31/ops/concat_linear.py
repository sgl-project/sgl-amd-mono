# SPDX-License-Identifier: Apache-2.0
"""Project five DSpark hidden states directly into one local BF16 output.

A workgroup owns a rectangle of the result and a consecutive slice of K.
Two tap descriptors suffice for every such slice. No temporary concatenation
or table of device pointers is needed, including for strided inputs.
"""

from collections.abc import Sequence
from contextlib import nullcontext
from functools import cache
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.operators import Rows, lookup
from sgl_amd_mono.common.ops import mfma_bf16, rsrc, written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

SOURCES = kernel_sources(__name__)
HIDDEN, TAPS, OUT = 6144, 5, 1536
K = TAPS * HIDDEN
WEIGHT_SHAPE = OUT, K
TAP_STEPS = HIDDEN // 32


class Tile(NamedTuple):
    """One wave produces row_tiles by col_tiles 16×16 output tiles."""

    waves: int
    row_tiles: int
    col_tiles: int
    splits: int
    direct: bool = False
    lookahead: int = 1


# MI350X, BF16 projection and sum. K boundaries fix the accumulation order.
# Tune only the workgroup shape, tap staging and load distance.
SCHEDULE = (
    Rows(1, 56, Tile(4, 4, 3, 32, direct=True), "skip the LDS round trip"),
    Rows(57, 64, Tile(4, 4, 3, 32), "share all 64 rows across four waves"),
    Rows(65, 96, Tile(6, 6, 2, 32), "one 96-row block"),
    Rows(97, 128, Tile(4, 8, 3, 32, lookahead=2), "one 128-row block"),
    Rows(129, 192, Tile(6, 6, 2, 16), "two 96-row blocks"),
    Rows(193, 256, Tile(4, 8, 3, 16, lookahead=2), "two 128-row blocks"),
    Rows(257, 448, Tile(4, 4, 3, 8), "reuse taps across three column tiles"),
    Rows(449, 512, Tile(8, 7, 2, 8, lookahead=2), "keep five row blocks in flight"),
    Rows(513, 640, Tile(4, 4, 4, 8), "reuse each load across four column tiles"),
    Rows(641, 1024, Tile(8, 8, 3, 8), "share tap data across eight waves"),
    Rows(1025, 2048, Tile(8, 8, 3, 4), "four partials for long prefills"),
)
MAX_ROWS = SCHEDULE[-1].last


@cache
def build_gemm(tile: Tile):
    keyed = key_tuple(tile._asdict(), SOURCES)
    waves, row_tiles, col_tiles, splits, direct, lookahead = tile
    assert lookahead in (1, 2)
    # On MI350X six-wave tiles run faster with compiler scheduling.
    issue_order = nullcontext if waves == 6 else written_order
    tiles = row_tiles * col_tiles
    loads = row_tiles if direct else (row_tiles + waves - 1) // waves
    # LDS stores a 16 x 32 BF16 tile per wave. Pad the 256 dwords
    # to shift consecutive tiles to different banks.
    plane_stride = 256 + 16
    row_step = 8 if direct else 8 * waves
    steps = K // (32 * splits)
    operands = loads + col_tiles
    col_groups = OUT // (16 * waves * col_tiles)
    assert col_groups * 16 * waves * col_tiles == OUT
    assert steps * splits == TAPS * TAP_STEPS and steps % 2 == 0
    # The two-stage loop operates on pairs of MFMA steps and visits
    # at most two adjacent taps. Check both assumptions at build time.
    assert TAP_STEPS % 2 == 0
    assert all(
        ((s + 1) * steps - 1) // TAP_STEPS - s * steps // TAP_STEPS <= 1
        for s in range(splits)
    )

    @fx.struct
    class Shared:
        a: fx.Array[fx.Int32, 2 * loads * waves * plane_stride, 16]

    name = f"m31_tap_w{waves}_m{row_tiles}_n{col_tiles}_k{splits}"

    @flyc.kernel(
        name=f"{name}_d{int(direct)}_p{lookahead}",
        known_block_size=[64 * waves, 1, 1],
    )
    def project(
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        x0: fx.Int64,
        sx0: fx.Int32,
        x1: fx.Int64,
        sx1: fx.Int32,
        x2: fx.Int64,
        sx2: fx.Int32,
        x3: fx.Int64,
        sx3: fx.Int32,
        x4: fx.Int64,
        sx4: fx.Int32,
    ):
        # Adjacent workgroups cover K partitions of one panel, then advance along N.
        t, cta = fx.thread_idx.x, fx.block_idx.x
        lane = t % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, t // 64))
        panel = (cta // splits) % col_groups
        block = cta // (splits * col_groups)
        part = cta % splits
        col0 = (panel * waves + wave) * col_tiles
        row0 = block * (row_tiles * 16)
        w = rsrc(weight, K * OUT * 2)
        weight_lane = lane * 4
        if const_expr(direct):
            # The lane reads its own eight BF16 values for each 16-row tile.
            row, segment = row0 + lane % 16, lane // 16
        else:
            # Four adjacent lanes load a row, then transpose for MFMA in LDS.
            row, segment = row0 + t // 4, lane % 4
            sm = fx.SharedAllocator().allocate(Shared).peek().a.ptr
            # XOR each row with twice its column group to spread writes
            # over LDS banks. MFMA lanes apply the same XOR on read.
            write = (wave * 64 + segment * 16 + ((lane // 4) ^ (segment * 2))) * 4
            pad = wave * (plane_stride - 256)

        # A K partition can cross at most one boundary of the five taps.
        # Bind its two possible descriptors once outside the MFMA loop.
        start = part * steps
        left = start // TAP_STEPS
        avail = (left + 1) * TAP_STEPS - start
        boundary = (avail < steps).select(avail, fx.Int32(steps))
        xs = (x0, x1, x2, x3, x4)
        strides = (sx0, sx1, sx2, sx3, sx4)
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]

        for side in range_constexpr(2):
            which = left + side
            base, stride = x0, sx0
            for i in range_constexpr(1, TAPS):
                base = (which == i).select(xs[i], base)
                stride = (which == i).select(strides[i], stride)
            first = start + (fx.Int32(0), boundary)[side]
            count = (boundary, steps - boundary)[side]
            a = rsrc(base, fx.Int64(rows) * fx.Int64(stride) * 2)
            a_offset = row * (stride // 2) + segment * 4
            a_offset = a_offset + (first - which * TAP_STEPS) * 16
            w_offset = (col0 * (K // 32) + first) * 256 + weight_lane

            def load_inputs(i):
                return [
                    bo.buffer_load(
                        a,
                        a_offset + i * 16 + j * row_step * stride,
                        vec_width=4,
                        dtype=fx.Int32,
                    )
                    for j in range_constexpr(loads)
                ]

            # Load taps first when the next iteration immediately needs them
            # in LDS. With two iterations in flight, issue the weights first.
            def issue(i):
                if const_expr(lookahead == 1):
                    inputs = load_inputs(i)
                weights = [
                    bo.buffer_load(
                        w, w_offset + i * 256 + j * (K * 8), vec_width=4, dtype=fx.Int32
                    )
                    for j in range_constexpr(col_tiles)
                ]
                if const_expr(lookahead == 2):
                    inputs = load_inputs(i)
                return [fx.as_ir_value(x) for x in inputs + weights]

            if count > 0:
                initial = [fx.as_ir_value(v) for v in acc]
                for i in range_constexpr(lookahead):
                    initial = initial + issue(fx.Int32(i))
                final = initial
                for iteration, reg in range(
                    fx.Index(0), fx.Index(count // 2), fx.Index(1), init=initial
                ):
                    # Each staged phase publishes one LDS half and retires
                    # reads of the other. The register queue also covers
                    # direct loads, which need no cross-wave barrier.
                    with issue_order():
                        for phase in range_constexpr(2):
                            if const_expr(not direct):
                                lds = sm + phase * (waves * loads * plane_stride)
                                for i in range_constexpr(loads):
                                    fx.generic_store(
                                        lds + i * (waves * plane_stride) + write + pad,
                                        Vec(reg[tiles + i]),
                                    )
                            nxt = fx.Int32(iteration) * 2 + phase + lookahead
                            preload = issue((nxt < count).select(nxt, fx.Int32(0)))
                            if const_expr(direct):
                                xrows = [
                                    Vec(reg[tiles + i]).bitcast(fx.BFloat16)
                                    for i in range_constexpr(row_tiles)
                                ]
                            else:
                                fx.gpu.barrier()
                                read = (lane ^ ((lane // 16) * 2)) * 4
                                xrows = [
                                    fx.generic_load(
                                        lds + i * plane_stride + read, count=4
                                    ).bitcast(fx.BFloat16)
                                    for i in range_constexpr(row_tiles)
                                ]
                            weights = [
                                Vec(reg[tiles + loads + j]).bitcast(fx.BFloat16)
                                for j in range_constexpr(col_tiles)
                            ]
                            vals = [
                                mfma_bf16(
                                    weights[j], xrows[i], Vec(reg[i * col_tiles + j])
                                )
                                for i in range_constexpr(row_tiles)
                                for j in range_constexpr(col_tiles)
                            ]
                            reg = (
                                [fx.as_ir_value(v) for v in vals]
                                + list(reg[tiles + operands :])
                                + preload
                            )
                    final = yield reg
                acc = [Vec(final[i]) for i in range_constexpr(tiles)]

        dst = rsrc(partials, fx.Int64(rows) * (splits * OUT * 4))
        for i in range_constexpr(row_tiles):
            out_row = row0 + 16 * i + lane % 16
            begin = (part * rows + out_row) * OUT + col0 * 16 + (lane // 16) * 4
            for j in range_constexpr(col_tiles):
                bo.buffer_store(
                    acc[i * col_tiles + j], dst, begin + 16 * j, mask=out_row < rows
                )

    @flyc.jit
    def launch_project(
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        x0: fx.Int64,
        sx0: fx.Int32,
        x1: fx.Int64,
        sx1: fx.Int32,
        x2: fx.Int64,
        sx2: fx.Int32,
        x3: fx.Int64,
        sx3: fx.Int32,
        x4: fx.Int64,
        sx4: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        groups = (rows + 16 * row_tiles - 1) // (16 * row_tiles)
        project(
            weight, partials, rows, x0, sx0, x1, sx1, x2, sx2, x3, sx3, x4, sx4
        ).launch(
            block=(waves * 64, 1, 1),
            grid=(fx.Int64(groups * splits * col_groups), 1, 1),
            stream=stream,
        )

    return launch_project


@cache
def build_sum(splits: int):
    """Reduce contiguous vectors in split order with one final BF16 rounding."""
    keyed = key_tuple(locals(), SOURCES)
    width = 4
    threads = 128
    assert OUT % (threads * width) == 0

    @flyc.kernel(name=f"m31_tap_sum_{splits}", known_block_size=[threads, 1, 1])
    def reduce_panels(parts: fx.Int64, dest: fx.Int64, n: fx.Int32):
        vec = fx.block_idx.x * threads + fx.thread_idx.x
        pitch = n * OUT
        panel = rsrc(parts, fx.Int64(pitch) * (4 * splits))
        total = Vec.filled(width, 0.0, fx.Float32)
        for k in range_constexpr(splits):
            total = total + Vec(
                bo.buffer_load(
                    panel, k * pitch + width * vec, vec_width=width, dtype=fx.Float32
                )
            )
        dst = rsrc(dest, fx.Int64(pitch) * 2)
        bo.buffer_store(
            total.to(fx.BFloat16).bitcast(fx.Int32), dst, vec * (width // 2)
        )

    @flyc.jit
    def launch_sum(parts: fx.Int64, dest: fx.Int64, n: fx.Int32, stream: fx.Stream):
        _ = keyed
        blocks = n * (OUT // (threads * width))
        reduce_panels(parts, dest, n).launch(
            grid=(fx.Int64(blocks), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch_sum


def _check_weight(w: torch.Tensor) -> str | None:
    if tuple(w.shape) != WEIGHT_SHAPE or w.dtype != torch.bfloat16:
        return f"expected bf16 weight {WEIGHT_SHAPE}, got {w.dtype} {tuple(w.shape)}"
    if w.device.type not in ("cuda", "meta"):
        return "expected a device weight"
    return None


def _packed_view(w: torch.Tensor) -> torch.Tensor:
    """One packed weight panel gives each MFMA lane eight consecutive values."""
    return w.reshape(OUT // 16, 16, K // 32, 4, 8).transpose(1, 2).transpose(2, 3)


def _check_output(
    taps: Sequence[torch.Tensor], out: torch.Tensor, width: int
) -> str | None:
    rows = taps[0].size(0)
    if out.shape != (rows, width) or out.dtype != torch.bfloat16:
        return f"out is {tuple(out.shape)}, expected bf16 {(rows, width)}"
    if out.device != taps[0].device or not out.is_contiguous():
        return f"expected contiguous output on {taps[0].device}"
    if not rows or out.is_meta:
        return None

    # Check every tap before writing the first chunk. Rows can be padded, so
    # test the last row starting before the output ends, including its offset.
    start = out.data_ptr()
    end = start + out.nbytes
    itemsize = out.element_size()
    for i, tap in enumerate(taps):
        base = tap.data_ptr()
        pitch = tap.stride(0) * itemsize
        last = min(rows - 1, (end - 1 - base) // pitch)
        if last >= 0 and base + last * pitch + HIDDEN * itemsize > start:
            return f"out overlaps tap {i}"
    return None


class ConcatLinear:
    """Compute cat(taps, -1) @ weight.T, accumulating in FP32 in split order."""

    def __init__(self, weight: torch.Tensor):
        self._packed = _packed_view(weight).contiguous().view(OUT, K)

    def reload(self, weight: torch.Tensor) -> None:
        """Refresh graph-visible storage without replacing its address."""
        if reason := _check_weight(weight):
            raise ValueError(reason)
        if weight.device != self._packed.device:
            raise ValueError("weight device changed during reload")
        panel = _packed_view(weight)
        self._packed.view_as(panel).copy_(panel)

    def blocker(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> str | None:
        if len(taps) != TAPS:
            return f"received {len(taps)} taps, expected {TAPS}"
        if taps[0].ndim != 2:
            return "tap 0 must have two dimensions"
        rows = taps[0].size(0)
        device = self._packed.device
        for i, tap in enumerate(taps):
            if (
                tap.shape != (rows, HIDDEN)
                or tap.dtype != torch.bfloat16
                or tap.device != device
            ):
                return f"tap {i} must be a bf16 matrix of shape {(rows, HIDDEN)} on {device}"
            stride = tap.stride(0)
            if (
                tap.stride(1) != 1
                or stride < HIDDEN
                or stride % 8
                or stride * min(rows, MAX_ROWS) >= 2**31
            ):
                return f"unsupported tap {i} strides {tap.stride()}"
        return _check_output(taps, out, OUT) if out is not None else None

    def _partials(self, tile: Tile, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Expose FP32 panels to the optional fused peer gather."""
        if self._packed.is_meta:
            raise ValueError("cannot execute ConcatLinear prepared on a meta device")
        rows = taps[0].size(0)
        parts = self._packed.new_empty((tile.splits, rows, OUT), dtype=torch.float32)
        _run_compiled(
            build_gemm(tile),
            self._packed.data_ptr(),
            parts.data_ptr(),
            rows,
            *(v for x in taps for v in (x.data_ptr(), x.stride(0))),
            torch.cuda.current_stream(self._packed.device),
        )
        return parts

    def _run(self, tile: Tile, taps: Sequence[torch.Tensor], out: torch.Tensor) -> None:
        parts = self._partials(tile, taps)
        _run_compiled(
            build_sum(tile.splits),
            parts.data_ptr(),
            out.data_ptr(),
            out.size(0),
            torch.cuda.current_stream(self._packed.device),
        )

    def warm_up(self) -> None:
        if self._packed.is_meta:
            raise ValueError("cannot warm up ConcatLinear prepared on a meta device")
        taps = [self._packed.new_zeros((1, HIDDEN))] * TAPS
        out = self._packed.new_empty((1, OUT))
        for row in SCHEDULE:
            self._run(row.config, taps, out)

    def __call__(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        n = taps[0].size(0)
        if out is None:
            out = self._packed.new_empty((n, OUT))
        if 0 < n <= MAX_ROWS:
            self._run(lookup(SCHEDULE, n).config, taps, out)
        else:
            for i in range(0, n, MAX_ROWS):
                part = slice(i, i + MAX_ROWS)
                tile = lookup(SCHEDULE, min(MAX_ROWS, n - i)).config
                self._run(tile, [x[part] for x in taps], out[part])
        return out


def prepare(weight: torch.Tensor) -> ConcatLinear | str:
    """Prepare one local projection. The original weight is never mutated."""
    reason = _check_weight(weight)
    return reason if reason else ConcatLinear(weight)
