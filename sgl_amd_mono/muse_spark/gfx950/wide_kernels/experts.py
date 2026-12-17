# SPDX-License-Identifier: Apache-2.0
"""Local MXFP4 expert launches for the prequantized TP8 verify path."""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op
from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import (
    _expert_a4,
    _load_w,
    _route_quant_a4,
    _s_offset,
)

SGLANG_READS = {
    "kernels/ops/moe/mxfp4_compact_a4_moe.py": (
        "_expert_a4",
        "_load_w",
        "_s_offset",
        "_route_quant_a4",
        "_route_quant_a4(LOAD)",
    ),
}


# (BM, BN, BK) for the preshuffled 4096-wide gate/up and down projections.
# The two launches share the same block-to-expert mapping. Larger M tiles
# let frequently selected experts reuse a weight tile across more routes.
def _tiles(rows):
    if rows == 32 or 192 <= rows < 384:
        return 32, 64, 256
    if rows == 512:
        return 64, 128, 256
    return (16 if rows < 128 else 32), 64, 512


def _projections(m, bn, bk):
    """(N tile, K tile, waves, pipeline stages, waves_per_eu) for gate/up, then down.

    The first projection streams two weight matrices and requantizes the
    activation; the second only streams one and writes BF16 slots. Sharing
    the route blocks doesn't require sharing the inner tiling.
    """
    default = (bn, bk, 4, 2, 0)
    if m == 32:
        return (32, 256, 2, 3, 4), (32, 256, 2, 2, 4)
    if m == 64:
        return (32, 256, 2, 2, 0), (64, 256, 2, 2, 0)
    if m == 128:
        return (32, 512, 2, 2, 0), (64, 128, 2, 3, 0)
    if m == 256:
        return (32, 512, 2, 2, 0), (64, 128, 2, 3, 0)
    if m == 512:
        return (64, 256, 2, 3, 0), default
    return default, default


class InlineQueue:
    """Top-8 routing writes slots per expert and a compact list of live blocks."""

    def __init__(self, m, start, device):
        self.bm = _tiles(m)[0]
        self.start = start
        self.stride = triton.next_power_of_2(8 * m)
        self.blocks = triton.cdiv(m * 8 + 32 * (self.bm - 1), self.bm)
        self.pitch = triton.next_power_of_2(self.blocks)
        self.count = torch.empty(33, device=device, dtype=torch.int32)
        self.sid = torch.empty(32 * self.stride, device=device, dtype=torch.int32)
        # First plane: local expert index. Second: block in the slot buffer.
        self.eid = torch.empty(2 * self.pitch, device=device, dtype=torch.int32)

    def args(self):
        return (
            self.count,
            self.sid,
            self.eid,
            self.stride,
            self.bm,
            self.pitch,
            self.start,
        )


@triton.jit
def _expert_by_count(
    x,
    scale,
    w,
    ws,
    sid,
    eid,
    y,
    ys,
    rows: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    act: tl.constexpr,
    bm: tl.constexpr,
    shuffled: tl.constexpr,
    pitch: tl.constexpr = 0,
):
    tl.static_assert(shuffled)
    # Queue entries are dense and padded with the slot sentinel "rows".
    # Trim each expert's last block without a second work list or launch.
    block = tl.program_id(1)
    source = tl.load(eid + pitch + block) if pitch else block
    if tl.load(eid + block) >= 0:
        # _expert_a4 adds block * tile_m itself. Adjust for both the
        # scatter buffer's physical block index and smaller tail tiles.
        base = sid + (source - block) * bm
        if bm == 16:
            _expert_a4(x, scale, w, ws, base, eid, y, ys, rows, bn, bk, act, bm, True)
        else:
            if tl.load(sid + source * bm + 16) < rows:
                _expert_a4(
                    x, scale, w, ws, base, eid, y, ys, rows, bn, bk, act, bm, True
                )
            else:
                small = sid + source * bm - block * 16
                _expert_a4(
                    x, scale, w, ws, small, eid, y, ys, rows, bn, bk, act, 16, True
                )


@triton.jit
def _striped_expert(
    x,
    scale,
    w,
    ws,
    sid,
    eid,
    y,
    ys,
    rows: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    act: tl.constexpr,
    bm: tl.constexpr,
    shuffled: tl.constexpr,
    pitch: tl.constexpr = 0,
):
    # Adjacent CTAs walk different stripes of the same expert. The inner
    # operator adds pid * bn, so only pass the displacement. Both packed
    # layouts repeat every 32 columns; the K loop and row queue stay intact.
    tl.static_assert(shuffled and bn % 32 == 0)
    stripes: tl.constexpr = 4 if act and rows == 4096 else 2
    pid = tl.program_id(0)
    column = pid % stripes * (4096 // stripes // bn) + pid // stripes
    delta = (column - pid) * bn
    w = w + delta * 2048
    ws = ws + delta * 128
    if act:
        _expert_by_count(
            x,
            scale,
            w,
            ws,
            sid,
            eid,
            y + delta // 2,
            ys + delta // 32,
            rows,
            bn,
            bk,
            True,
            bm,
            True,
            pitch,
        )
    else:
        _expert_a4(
            x, scale, w, ws, sid, eid, y + delta, ys, rows, bn, bk, False, bm, True
        )


@triton.jit
def _down_contiguous_body(
    x, xs, w, ws, base_sid, expert, col, out, rows: tl.constexpr, bm: tl.constexpr
):
    slot = tl.load(base_sid + tl.arange(0, bm))
    live = slot < rows
    acc = tl.zeros((bm, 64), tl.float32)
    groups = tl.arange(0, 2)
    offset = groups[:, None] * 4096 + tl.arange(0, 256)[None, :]
    wp = w + expert * (4096 * 2048)
    sp = ws + (expert * 4096 + col) * 128
    for i in range(16):
        a = tl.load(
            x + slot[:, None] * 2048 + i * 128 + tl.arange(0, 128)[None, :],
            live[:, None],
            0,
        )
        scale = tl.load(
            xs + slot[:, None] * 128 + i * 8 + tl.arange(0, 8)[None, :],
            live[:, None],
            127,
        )
        weight = _load_w(wp, col, i * 128, 64, 128, True)
        packed = tl.load(sp + i * 256 + offset, cache_modifier=".cg")
        tiles = tl.reshape(packed, (2, 1, 4, 16, 2, 2))
        scales = tl.reshape(tl.permute(tiles, (0, 5, 3, 1, 4, 2)), (64, 8))
        acc = tl.dot_scaled(a, scale, "e2m1", weight, scales, "e2m1", acc)
    n = col + tl.arange(0, 64)
    tl.store(out + slot[:, None] * 4096 + n[None, :], acc, live[:, None])


@triton.jit
def _down_contiguous_scales(
    x,
    xs,
    w,
    ws,
    sid,
    eid,
    out,
    rows: tl.constexpr,
    bm: tl.constexpr,
    pitch: tl.constexpr,
):
    block, col = tl.program_id(1), tl.program_id(0) * 64
    expert = tl.load(eid + block)
    source = tl.load(eid + pitch + block) if pitch else block
    if expert >= 0:
        if bm == 32 and tl.load(sid + source * bm + 16) >= rows:
            _down_contiguous_body(
                x, xs, w, ws, sid + source * bm, expert, col, out, rows, 16
            )
        else:
            _down_contiguous_body(
                x, xs, w, ws, sid + source * bm, expert, col, out, rows, bm
            )


def allocate_routes(m, device):
    """Every slot can be local; each expert can waste BM - 1 padding rows."""
    bm = _tiles(m)[0]
    rows = m * 8
    capacity = rows + 32 * (bm - 1)
    nb = triton.cdiv(capacity, bm)
    sid = torch.empty(capacity, device=device, dtype=torch.int32)
    eid = torch.empty(nb, device=device, dtype=torch.int32)
    layout = (
        triton.next_power_of_2(rows),
        triton.next_power_of_2(triton.cdiv(rows, bm)),
        bm,
        nb,
        triton.next_power_of_2(nb),
    )
    return sid, eid, layout


@triton.jit
def _block_product(
    x,
    xs,
    w,
    ws,
    sid,
    expert,
    out,
    scales,
    up: tl.constexpr,
    m: tl.constexpr,
    bm: tl.constexpr,
):
    # Four gate tiles make one contiguous input tile of the down GEMM.
    # The packed block pitch is independent of how many routes are live.
    pitch: tl.constexpr = 64 if m == 512 else 32
    pack: tl.constexpr = pitch * 4
    bn: tl.constexpr = pitch if up else 2 * pitch
    bk: tl.constexpr = (256 if m == 512 else 512) if up else pack
    width: tl.constexpr = 8192 if up else 4096
    block = tl.program_id(1)
    if m == 128:
        col = tl.program_id(0) * bn
    else:
        pid = tl.program_id(0)
        stripes: tl.constexpr = 4 if up else 2
        col = (pid % stripes * (4096 // stripes // bn) + pid // stripes) * bn
    rows = tl.arange(0, bm)
    slot = tl.load(sid + block * pitch + rows)
    valid = slot < m * 8
    wp = w + expert * (width * 2048)
    sp = ws + expert * (width * 128)
    n = col + tl.arange(0, bn)
    acc = tl.zeros((bm, bn), tl.float32)
    if up:
        second = tl.zeros((bm, bn), tl.float32)
    for k in range(4096 // bk):
        s_col = k * (bk // 32) + tl.arange(0, bk // 32)
        if up:
            row = slot // 8
            offset = k * (bk // 2) + tl.arange(0, bk // 2)
            a_addr = row[:, None] * 2048 + offset[None, :]
            s_addr = row[:, None] * 128 + s_col[None, :]
        else:
            record = (block * (4096 // pack) + k) * pitch + rows
            a_addr = record[:, None] * (pack // 2) + tl.arange(0, pack // 2)[None, :]
            s_addr = record[:, None] * (pack // 32) + tl.arange(0, pack // 32)[None, :]
        a = tl.load(x + a_addr, valid[:, None], 0)
        sa = tl.load(xs + s_addr, valid[:, None], 127)
        b = _load_w(wp, col, k * (bk // 2), bn, bk // 2, True)
        sb = tl.load(sp + _s_offset(n, s_col, True))
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        if up:
            right = _load_w(wp, 4096 + col, k * (bk // 2), bn, bk // 2, True)
            sr = tl.load(sp + _s_offset(n + 4096, s_col, True))
            second = tl.dot_scaled(a, sa, "e2m1", right, sr, "e2m1", second)

    if up:
        value = (acc * tl.sigmoid(acc) * second).to(tl.bfloat16)
        # Keep the BF16 boundary, E8M0 scale and ties-to-even rule.
        # gfx950 can pack each pair of normalized values in one instruction.
        q, sc = _mxfp4_quant_op(value.to(tl.float32), bn, bm, 32, 0, True)
        record = (block * (4096 // pack) + col // pack) * pitch + rows
        if pitch == 32:
            # Each 32-column tile contributes one scale per row.
            sub = col // 32 % 4
            tl.store(
                out + record[:, None] * 64 + sub * 16 + tl.arange(0, 16)[None, :],
                q,
                valid[:, None],
            )
            tl.store(scales + record[:, None] * 4 + sub, sc, valid[:, None])
        else:
            sub = col % pack
            tl.store(
                out + record[:, None] * 128 + sub // 2 + tl.arange(0, 32)[None, :],
                q,
                valid[:, None],
            )
            tl.store(
                scales + record[:, None] * 8 + sub // 32 + tl.arange(0, 2)[None, :],
                sc,
                valid[:, None],
            )
    else:
        # Only the down store needs the token's original top-8 slot.
        tl.store(out + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


@triton.jit
def _block_expert(
    x,
    xs,
    w,
    ws,
    sid,
    eid,
    out,
    scales,
    up: tl.constexpr,
    m: tl.constexpr,
    pitch: tl.constexpr,
):
    block = tl.program_id(1)
    expert = tl.load(eid + block)
    if expert >= 0:
        _block_product(x, xs, w, ws, sid, expert, out, scales, up, m, pitch)


def _block_experts(q, qs, w13, w2, s13, s2, sid, eid, out):
    # The queue already pads the slots. Keep each block together between
    # the two projections instead of scattering the 32/64-channel tiles.
    m = q.shape[0]
    bm, bn, bk = _tiles(m)
    (gn, _, gw, gs, gwpe), (dn, dk, dw, ds, dwpe) = _projections(m, bn, bk)
    assert gn == bm and dk == 4 * gn and dn == 2 * gn
    blocks = eid.numel()
    packed = q.new_empty((blocks, 4096 // dk, bm, dk // 2))
    scales = qs.new_empty((blocks, 4096 // dk, bm, dk // 32))
    g_extra = {"waves_per_eu": gwpe} if gwpe else {}
    d_extra = {"waves_per_eu": dwpe} if dwpe else {}
    _block_expert[(4096 // gn, blocks)](
        q,
        qs,
        w13,
        s13,
        sid,
        eid,
        packed,
        scales,
        True,
        m,
        bm,
        num_warps=gw,
        num_stages=gs,
        matrix_instr_nonkdim=16,
        **g_extra,
    )
    _block_expert[(4096 // dn, blocks)](
        packed,
        scales,
        w2,
        s2,
        sid,
        eid,
        out,
        out,
        False,
        m,
        bm,
        num_warps=dw,
        num_stages=ds,
        matrix_instr_nonkdim=16,
        **d_extra,
    )
    return out


@triton.jit
def _gate_native_body(
    x,
    xs,
    w,
    ws,
    base_sid,
    expert,
    col,
    out,
    scales,
    rows: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    bm: tl.constexpr,
):
    slot = tl.load(base_sid + tl.arange(0, bm))
    valid = slot < rows
    row = slot // 8
    wp = w + expert * (8192 * 2048)
    sp = ws + expert * (8192 * 128)
    n = col + tl.arange(0, bn)
    acc = tl.zeros((bm, bn), tl.float32)
    up = tl.zeros((bm, bn), tl.float32)
    for k in range(4096 // bk):
        sc = k * (bk // 32) + tl.arange(0, bk // 32)
        a = tl.load(
            x + row[:, None] * 2048 + k * (bk // 2) + tl.arange(0, bk // 2)[None, :],
            valid[:, None],
            0,
        )
        sa = tl.load(xs + row[:, None] * 128 + sc[None, :], valid[:, None], 127)
        b = _load_w(wp, col, k * (bk // 2), bn, bk // 2, True)
        sb = tl.load(sp + _s_offset(n, sc, True))
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        b_up = _load_w(wp, 4096 + col, k * (bk // 2), bn, bk // 2, True)
        sb_up = tl.load(sp + _s_offset(n + 4096, sc, True))
        up = tl.dot_scaled(a, sa, "e2m1", b_up, sb_up, "e2m1", up)
    val = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16)
    q, qsc = _mxfp4_quant_op(val.to(tl.float32), bn, bm, 32, 0, True)
    tl.store(
        out + slot[:, None] * 2048 + (col // 2) + tl.arange(0, bn // 2)[None, :],
        q,
        valid[:, None],
    )
    tl.store(
        scales + slot[:, None] * 128 + (col // 32) + tl.arange(0, bn // 32)[None, :],
        qsc,
        valid[:, None],
    )


@triton.jit
def _gate_native_inline(
    x,
    xs,
    w,
    ws,
    sid,
    eid,
    out,
    scales,
    rows: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    bm: tl.constexpr,
    pitch: tl.constexpr,
):
    block = tl.program_id(1)
    expert = tl.load(eid + block)
    source = tl.load(eid + pitch + block) if pitch else block
    if expert >= 0:
        col = tl.program_id(0) * bn
        if bm == 32 and tl.load(sid + source * bm + 16) >= rows:
            _gate_native_body(
                x,
                xs,
                w,
                ws,
                sid + source * bm,
                expert,
                col,
                out,
                scales,
                rows,
                bn,
                bk,
                16,
            )
        else:
            _gate_native_body(
                x,
                xs,
                w,
                ws,
                sid + source * bm,
                expert,
                col,
                out,
                scales,
                rows,
                bn,
                bk,
                bm,
            )


def wide_experts(q, qs, ids, weights, local_start, queue=None):
    m = ids.shape[0]
    w13, w2, s13, s2 = weights
    bm, bn, bk = _tiles(m)
    rows = m * 8
    inline = isinstance(queue, InlineQueue)
    if inline:
        sid, eid = queue.sid, queue.eid
    elif queue is not None:
        sid, eid = queue
    else:
        sid, eid, layout = allocate_routes(m, q.device)
        _route_quant_a4[(32,)](
            ids,
            sid,
            eid,
            q,
            q,
            qs,
            None,  # LOAD: no per-expert load counts
            m,
            local_start,
            32,
            *layout,
            False,
            num_warps=4,
        )
    nb = queue.blocks if inline else eid.numel()
    out = torch.empty((rows, 4096), device=q.device, dtype=torch.bfloat16)
    if m in (128, 256, 512) and not inline:
        return _block_experts(q, qs, w13, w2, s13, s2, sid, eid, out)
    inter = torch.empty((rows, 2048), device=q.device, dtype=torch.uint8)
    scales = torch.empty((rows, 128), device=q.device, dtype=torch.uint8)
    gate, down = _projections(m, bn, bk)
    gn, gk, gw, gs, gwpe = gate
    dn, dk, dw, ds, dwpe = down
    g_extra = {"waves_per_eu": gwpe} if gwpe else {}
    d_extra = {"waves_per_eu": dwpe} if dwpe else {}
    gate_kernel = _expert_by_count if inline or m in (32, 128, 512) else _expert_a4
    down_kernel = _expert_by_count if inline or m == 32 else _expert_a4
    if m in (64, 512):
        gate_kernel = _striped_expert
    extra = (queue.pitch,) if inline else ()
    if m == 32:
        _gate_native_inline[(4096 // gn, nb)](
            q,
            qs,
            w13,
            s13,
            sid,
            eid,
            inter,
            scales,
            rows,
            gn,
            gk,
            bm,
            queue.pitch if inline else 0,
            num_warps=gw,
            num_stages=gs,
            matrix_instr_nonkdim=16,
            **g_extra,
        )
        _down_contiguous_scales[(64, nb)](
            inter,
            scales,
            w2,
            s2,
            sid,
            eid,
            out,
            rows,
            bm,
            queue.pitch if inline else 0,
            num_warps=dw,
            num_stages=ds,
            matrix_instr_nonkdim=16,
            **d_extra,
        )
        return out
    gate_kernel[(4096 // gn, nb)](
        q,
        qs,
        w13,
        s13,
        sid,
        eid,
        inter,
        scales,
        rows,
        gn,
        gk,
        True,
        bm,
        True,
        *extra,
        num_warps=gw,
        num_stages=gs,
        matrix_instr_nonkdim=16,
    )
    if m in (64, 256):
        assert (dn, dk) == (64, 256)
        _down_contiguous_scales[(64, nb)](
            inter,
            scales,
            w2,
            s2,
            sid,
            eid,
            out,
            rows,
            bm,
            queue.pitch if inline else 0,
            num_warps=dw,
            num_stages=ds,
            matrix_instr_nonkdim=16,
        )
    else:
        down_kernel[(4096 // dn, nb)](
            inter,
            scales,
            w2,
            s2,
            sid,
            eid,
            out,
            out,
            rows,
            dn,
            dk,
            False,
            bm,
            True,
            *extra,
            num_warps=dw,
            num_stages=ds,
            matrix_instr_nonkdim=16,
        )
    return out
